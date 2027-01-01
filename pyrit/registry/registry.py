# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Registry base for PyRIT.

``Registry`` is the universal registry capability: discover classes, introspect
them into metadata, and construct configured instances from a type name plus a
flat argument dict. Construction routes through the shared
``resolve_constructor_args`` primitive, so simple values are coerced and
registry-reference parameters (e.g. a ``PromptTarget``) are resolved by name —
the same mechanism for every domain.

It owns a single add path: ``_discover()`` populates the catalog by calling
``register_class()``, which validates the class (its build contract must be
derivable and every reference parameter must map to a wired registry) before it
is stored. Validation therefore happens once, at registration time; there is no
separate post-hoc sweep.

Every PyRIT registry is a ``Registry``. Registries that additionally hold named,
pre-built component objects expose an ``instances`` property (an
``InstanceRegistry``); the class catalog itself only concerns classes. After this
layering, "instance" only ever means a built component object — never the
registry singleton.
"""

from __future__ import annotations

import inspect
import logging
import threading
import traceback
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, TypeVar, runtime_checkable

from pyrit.common.apply_defaults import keep_unset
from pyrit.models.catalog import RegistryEntryOrigin
from pyrit.registry.instance_registry import (
    DefaultInstanceRegistry,
    InstanceRegistry,
    SupportsIdentifier,
    creator_metadata,
    current_registration_origin,
    record_private_references,
)
from pyrit.registry.registry_metadata import RegistryMetadata
from pyrit.registry.resolution import (
    derive_parameters,
    resolve_constructor_args,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import ModuleType
    from typing import Self

    from pyrit.models import ComponentIdentifier, ComponentType, Parameter

logger = logging.getLogger(__name__)


@runtime_checkable
class Reconstructable(Protocol):
    """A component that can supply private constructor inputs."""

    def get_reconstruction_parameters(self) -> dict[str, object]:
        """Return server-only inputs; these must not be serialized as credentials."""
        ...


@runtime_checkable
class ReconstructionContext(Protocol):
    """A component that shares source-owned operational context."""

    def attach_reconstruction_source(self, source: object) -> None:
        """Attach context without changing the source's behavioral settings."""
        ...


T = TypeVar("T")
InstanceT = TypeVar("InstanceT", bound=SupportsIdentifier)
MetadataT = TypeVar("MetadataT", bound=RegistryMetadata)
ConfigurableT = TypeVar("ConfigurableT", bound="SupportsParamBag")


def _get_metadata_value(metadata: Any, *, key: str) -> tuple[bool, Any]:
    """
    Get a value from a metadata object by key.

    Checks direct attributes first, then falls back to the ``params`` dict
    (used by ComponentIdentifier). Returns a (found, value) tuple.

    Args:
        metadata: The metadata object to look up.
        key (str): The attribute or params key to find.

    Returns:
        tuple: (True, value) if found, (False, None) otherwise.
    """
    if hasattr(metadata, key):
        return True, getattr(metadata, key)

    params = getattr(metadata, "params", None)
    if isinstance(params, dict) and key in params:
        return True, params[key]

    return False, None


# Modules whose frames can sit between a constructor call and an argument-binding failure: PyRIT's
# constructor capture binds the arguments with inspect.Signature.bind before running __init__.
_ARGUMENT_BINDING_MODULES = frozenset({"inspect", "pyrit.common.constructor_capture"})


def _init_python_calls(cls: type) -> Any:
    """
    Return the ``__init__`` that calling ``cls`` runs, as Python and registration find it.

    That's the first one in a class namespace along the MRO. ``cls.__init__`` can differ when a metaclass
    changes attribute lookup, and ``inspect.getattr_static`` skips classes whose metaclass defines ``__dict__``.

    Args:
        cls (type): The class being constructed.

    Returns:
        Any: The ``__init__`` as stored in its class namespace.
    """
    return next(vars(base)["__init__"] for base in cls.__mro__ if "__init__" in vars(base))


def _binds_straight_to_init(cls: type) -> bool:
    """
    Tell whether calling ``cls`` binds its arguments straight to a plain ``__init__`` function.

    Anything that runs first could have rejected the arguments instead: a metaclass ``__call__`` or a ``__new__``
    of its own, or the abstract-class check. So could an ``__init__`` whose signature isn't its own code, such as
    a decorator's wrapper or a function with ``__signature__`` set.

    Args:
        cls (type): The class being constructed.

    Returns:
        bool: True if a missing-argument error from the call can only have come from ``__init__``.
    """
    init = _init_python_calls(cls)
    return (
        inspect.isfunction(init)
        and not hasattr(init, "__wrapped__")
        and not hasattr(init, "__signature__")
        and not inspect.isabstract(cls)
        and not any("__new__" in vars(base) for base in cls.__mro__ if base is not object)
        and not any("__call__" in vars(meta) for meta in type(cls).__mro__ if meta is not type)
    )


def _missing_constructor_arguments(cls: type, *, error: TypeError, supplied: dict[str, Any]) -> list[str]:
    """
    Name the ``__init__`` parameters a constructor TypeError says are missing, when that can be told reliably.

    That's when Python itself rejected the call's arguments, before any frame started, for a class that binds
    them straight to ``__init__``, or when ``inspect.Signature.bind`` rejected them in PyRIT's constructor
    capture, which binds against the signature read here; and supplying the names would let that signature bind.
    Any other error, such as one from constructor or decorator code, gets no names. A ``REQUIRED_VALUE`` default
    isn't named either: ``apply_defaults`` fills it or raises a ValueError itself.

    Args:
        cls (type): The class being constructed.
        error (TypeError): The error the constructor call raised.
        supplied (dict[str, Any]): The keyword arguments it was called with.

    Returns:
        list[str]: The missing parameter names, or an empty list if they can't be told reliably.
    """
    # The first traceback entry is the frame that made the call.
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__)][1:]
    if frames:
        if any(frame.f_globals.get("__name__") not in _ARGUMENT_BINDING_MODULES for frame in frames):
            return []
    elif not _binds_straight_to_init(cls):
        return []
    # The __init__ Python calls, which registration already read. Skip the receiver, whatever it's called.
    signature = inspect.signature(_init_python_calls(cls))
    missing = [
        parameter.name
        for parameter in list(signature.parameters.values())[1:]
        if parameter.default is inspect.Parameter.empty
        and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and parameter.name not in supplied
    ]
    # Binding can also fail for another reason, such as no slot for the instance, so check these are all it lacks.
    try:
        signature.bind(cls, **supplied, **dict.fromkeys(missing))
    except TypeError:
        return []
    return missing


def _matches_filters(
    metadata: Any,
    *,
    include_filters: dict[str, Any] | None = None,
    exclude_filters: dict[str, Any] | None = None,
) -> bool:
    """
    Check if a metadata object matches all provided filters.

    Supports filtering on any property of the metadata dataclass or on keys
    inside the ``params`` dict (for ComponentIdentifier metadata):

    - For simple types (str, int, bool): exact match comparison.
    - For sequence types (list, tuple): checks if the filter value is contained.

    Items must match ALL include_filters (AND logic) and must NOT match ANY
    exclude_filters.

    Args:
        metadata: The metadata dataclass instance to check.
        include_filters: Optional dict of filters that must ALL match.
        exclude_filters: Optional dict of filters that must ALL NOT match.

    Returns:
        bool: True if all include_filters match and no exclude_filters match.
    """
    if include_filters:
        for key, filter_value in include_filters.items():
            found, actual_value = _get_metadata_value(metadata, key=key)
            if not found:
                return False
            if isinstance(actual_value, (list, tuple)):
                if filter_value not in actual_value:
                    return False
            elif actual_value != filter_value:
                return False

    if exclude_filters:
        for key, filter_value in exclude_filters.items():
            found, actual_value = _get_metadata_value(metadata, key=key)
            if not found:
                continue
            if isinstance(actual_value, (list, tuple)):
                if filter_value in actual_value:
                    return False
            elif actual_value == filter_value:
                return False

    return True


class SupportsParamBag(Protocol):
    """Instances that can populate their parameter bag from a flat argument dict."""

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """Populate the instance's parameter bag from a flat argument dict."""
        ...


class Registry(ABC, Generic[T, MetadataT]):
    """
    Standalone base for PyRIT registries: a validated class catalog that builds instances.

    Provides the common infrastructure every registry needs:

    - Lazy discovery of classes (deferred until first access).
    - A single add path (``register_class``) that validates a class before storing it.
    - Metadata caching keyed by registry name.
    - Construction from a type name plus arguments (``create_instance``), routed
      through ``resolve_constructor_args`` so string values are coerced and
      registry-reference parameters are resolved by name from the owning domain.
    - Singleton support via ``get_registry_singleton()``.

    Subclasses provide the domain specifics:

    - ``_base_type()`` — the base class to discover (and the type the optional
      ``instances`` container is constrained to), imported lazily.
    - ``_discovery_package()`` — the package whose ``__all__`` is scanned for
      concrete subclasses of ``_base_type()``.
    - ``_metadata_class()`` — return the concrete metadata dataclass the base builds.

    The default ``_discover()`` scans ``_discovery_package().__all__`` for concrete
    ``_base_type()`` subclasses and registers each by class name. A registry whose
    discovery is genuinely different (e.g. a directory or filesystem scan) overrides
    ``_discover()`` instead of supplying the two hooks.

    Type Parameters:
        T: The type of classes being registered (e.g. ``Converter``).
        MetadataT: The metadata dataclass type (e.g. ``ConverterMetadata``).
    """

    # Whether components built or copied from external input ignore defaults registered with ``set_default_value``
    _external_input_skips_defaults: ClassVar[bool] = False

    # Class-level singleton instances, keyed by registry class.
    _singletons: dict[type, Registry[Any, Any]] = {}
    # Guards only the two class-level dicts below (fast dict lookups); it is never held
    # while a registry class is being constructed, so unrelated registry classes never
    # queue behind one another's constructor.
    _singletons_lock = threading.RLock()
    # Per-registry-class construction locks, so concurrent same-class callers converge
    # onto a single construction while different registry classes construct independently.
    _singleton_construction_locks: dict[type, threading.Lock] = {}

    def __init__(self, *, lazy_discovery: bool = True) -> None:
        """
        Initialize the registry.

        Args:
            lazy_discovery (bool): If True, discovery is deferred until first access.
                If False, discovery runs immediately in the constructor.
        """
        self._catalog_lock = threading.RLock()
        # Guards the (potentially slow) metadata build so concurrent callers single-flight
        # onto one build instead of each redoing it; never held while _catalog_lock is held,
        # so catalog reads (__contains__, get_class, ...) are never parked behind a build.
        self._metadata_build_lock = threading.RLock()
        self._classes: dict[str, type[T]] = {}
        self._temporary_class_names: set[str] = set()
        self._metadata_cache: dict[str, MetadataT] | None = None
        # Bumped on every catalog mutation so an in-flight metadata build can detect a
        # registration that landed mid-build and retry instead of caching a stale snapshot.
        self._catalog_version = 0
        self._discovered = False
        self._discovering = False
        self._lazy_discovery = lazy_discovery

        if not lazy_discovery:
            self._ensure_discovered()

    @classmethod
    def get_registry_singleton(cls) -> Self:
        """
        Get the singleton instance of this registry.

        Creates the instance on first call with default parameters. Construction
        happens under a per-class lock rather than the shared map lock, so a slow
        eager constructor (e.g. one that runs discovery synchronously) blocks only
        other callers of the *same* registry class; unrelated registry classes
        construct independently.

        Returns:
            The singleton instance of this registry class.
        """
        with cls._singletons_lock:
            instance = cls._singletons.get(cls)
            if instance is not None:
                return instance  # type: ignore[ty:invalid-explicit-return]
            construction_lock = cls._singleton_construction_locks.setdefault(cls, threading.Lock())

        with construction_lock:
            with cls._singletons_lock:
                instance = cls._singletons.get(cls)
                if instance is not None:
                    return instance  # type: ignore[ty:invalid-explicit-return]
            instance = cls()
            with cls._singletons_lock:
                cls._singletons[cls] = instance
            return instance  # type: ignore[ty:invalid-explicit-return]

    @classmethod
    def reset_registry_singleton(cls) -> None:
        """
        Reset the singleton instance.

        Useful for testing or when re-discovery is needed.
        """
        with cls._singletons_lock:
            if cls in cls._singletons:
                del cls._singletons[cls]

    @classmethod
    def set_registry_singleton(cls, instance: Self) -> None:
        """
        Replace this registry's singleton with an already constructed instance.

        Raises:
            TypeError: If the instance is not an instance of this registry class.
        """
        if not isinstance(instance, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(instance).__name__}.")
        with cls._singletons_lock:
            cls._singletons[cls] = instance

    def _ensure_discovered(self) -> None:
        """Ensure discovery has been performed. Runs discovery on first access."""
        with self._catalog_lock:
            if not self._discovered:
                self._discovering = True
                try:
                    self._discover()
                finally:
                    self._discovering = False
                self._discovered = True

    def _base_type(self) -> type[T]:
        """
        Return the domain base class to discover (e.g. ``PromptTarget``), imported lazily.

        Used by the default ``_discover`` to enumerate the base's concrete subclasses,
        and by instance-holding registries to constrain their ``instances`` container.
        Importing lazily keeps the heavy domain package out of module load so the
        registry's lazy discovery is preserved.

        Returns:
            type[T]: The domain base class.

        Raises:
            NotImplementedError: If neither ``_base_type`` nor ``_discover`` is overridden.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _base_type()/_discovery_package() or override _discover()."
        )

    def _discovery_package(self) -> ModuleType:
        """
        Return the package whose concrete subclasses the default ``_discover`` registers.

        Importing this package must load its component modules so the base type's
        subclasses exist in memory for enumeration.

        Returns:
            ModuleType: The domain package (e.g. ``pyrit.prompt_target``).

        Raises:
            NotImplementedError: If neither ``_discovery_package`` nor ``_discover`` is overridden.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _base_type()/_discovery_package() or override _discover()."
        )

    def _should_register_discovered_class(self, cls: type[T]) -> bool:
        """
        Determine whether a concrete subclass belongs in this registry.

        Args:
            cls (type[T]): The discovered concrete subclass.

        Returns:
            bool: True when the class belongs in the buildable catalog.
        """
        return True

    def _discover(self) -> None:
        """
        Populate the catalog with every concrete subclass of the domain base.

        Imports ``_discovery_package()`` and enumerates the recursive subclasses of
        ``_base_type()`` in memory, registering every concrete (non-abstract) one
        whose module lives under the discovery package. This finds classes by *type*
        rather than by walking the filesystem, so it is unaffected by packages that
        omit ``__init__.py``. Any names the package exports lazily (PEP 562
        ``__getattr__``) are materialized first so their classes are loaded before
        enumeration; packages without ``__all__`` (e.g. scenarios) are already fully
        imported, so that step is a no-op for them. Deprecated alias classes
        (docstring starting with ``"Deprecated alias"``) are skipped. Names come from
        ``_get_registry_name`` (class name by default; dotted paths for scenarios).
        Registries with bespoke discovery override this method instead of supplying
        ``_base_type``/``_discovery_package``.
        """
        package = self._discovery_package()
        base = self._base_type()
        package_name = package.__name__
        package_prefix = f"{package_name}."
        # Materialize lazily-exported classes so they are loaded before enumeration.
        # A lazy import backed by an optional dependency may fail; skip it rather
        # than fail the whole discovery (the class cannot be built without the dep).
        for exported_name in getattr(package, "__all__", ()):
            try:
                getattr(package, exported_name)
            except Exception as exc:
                logger.debug(f"Skipping lazily-exported '{exported_name}': {exc}")
        for cls in self._iter_concrete_subclasses(base):
            module = cls.__module__ or ""
            if module != package_name and not module.startswith(package_prefix):
                continue
            if not self._should_register_discovered_class(cls):
                logger.debug(f"Skipping non-buildable class: {cls.__name__}")
                continue
            if (cls.__doc__ or "").strip().startswith("Deprecated alias"):
                logger.debug(f"Skipping deprecated alias: {cls.__name__}")
                continue
            name = self._get_registry_name(cls)
            existing = self._classes.get(name)
            if existing is not None and existing is not cls:
                logger.warning(
                    f"{base.__name__} registry name collision: '{name}' conflicts with an "
                    f"already-registered class. Keeping {existing.__name__}, skipping {cls.__name__}."
                )
                continue
            self.register_class(cls, name=name)
            logger.debug(f"Registered {base.__name__} class: {name} ({cls.__name__})")

    @staticmethod
    def _iter_concrete_subclasses(base: type[T]) -> list[type[T]]:
        """
        Return every non-abstract subclass of ``base`` currently loaded in memory.

        Walks ``__subclasses__()`` recursively (deduplicating) and drops abstract
        classes. Results are sorted by ``(module, qualified name)`` for deterministic
        registration order.

        Args:
            base (type[T]): The domain base class to enumerate subclasses of.

        Returns:
            list[type[T]]: The concrete subclasses, in a stable order.
        """
        discovered: dict[int, type[T]] = {}
        stack = list(base.__subclasses__())
        while stack:
            cls = stack.pop()
            if id(cls) in discovered:
                continue
            discovered[id(cls)] = cls
            stack.extend(cls.__subclasses__())
        concrete = [cls for cls in discovered.values() if not inspect.isabstract(cls)]
        concrete.sort(key=lambda c: (c.__module__ or "", c.__qualname__))
        return concrete

    @abstractmethod
    def _metadata_class(self) -> type[MetadataT]:
        """
        Return the concrete metadata dataclass this registry builds.

        The base ``_build_metadata`` constructs this type from the common
        ``RegistryMetadata`` fields. Subclasses whose metadata carries extra
        fields beyond the common shape override ``_build_metadata`` instead.

        Returns:
            type[MetadataT]: The metadata dataclass (e.g. ``ConverterMetadata``).
        """

    def _build_metadata(self, name: str, cls: type[T]) -> MetadataT:
        """
        Build the metadata descriptor for a registered class.

        Populates the common ``RegistryMetadata`` fields — name/module, a
        first-paragraph description, the derived ``Parameter`` build contract, and
        any ``Param.ClassAttr`` class attributes — into the registry's
        ``_metadata_class``. Subclasses needing extra fields override this.

        Args:
            name (str): The catalog name (the registry key) for the class.
            cls (type[T]): The registered class to describe.

        Returns:
            MetadataT: A metadata descriptor for the registered class.
        """
        metadata_class = self._metadata_class()
        return metadata_class(
            class_name=cls.__name__,
            class_module=cls.__module__,
            class_description=metadata_class.summary_from_docstring(cls),
            registry_name=name,
            parameters=self._derive_parameters(cls),
            class_attributes=self._class_attributes(cls),
        )

    def _derive_parameters(self, cls: type[T]) -> tuple[Parameter, ...]:
        """
        Derive the class's ``Parameter`` build contract under this registry's identifier.

        Args:
            cls (type[T]): The class to introspect.

        Returns:
            tuple[Parameter, ...]: The derived build contract.
        """
        return tuple(
            derive_parameters(
                cls=cls,
                identifier_type=self._identifier_type(),
                seam_base_type=self._seam_base_type(),
            )
        )

    def _class_attributes(self, cls: type[T]) -> Mapping[str, Any]:
        """
        Read this registry's ``Param.ClassAttr`` class attributes off a class.

        Args:
            cls (type[T]): The class to read class-level attributes from.

        Returns:
            Mapping[str, Any]: Field-name → class-attribute value, empty when the
                registry has no domain identifier.
        """
        identifier_type = self._identifier_type()
        if identifier_type is None:
            return {}
        return identifier_type.get_class_attribute_values(cls)

    def _identifier_type(self) -> type[ComponentIdentifier] | None:
        """
        Return the domain identifier whose ``Param.*`` markers drive derivation.

        The base registry has no domain identifier, so no constructor parameter is
        treated as a registry reference. Domain registries (e.g.
        ``ConverterRegistry``) override this to return their identifier type so that
        ``Param.Exclude`` / ``Param.Include`` markers are honored.

        Returns:
            type[ComponentIdentifier] | None: The domain identifier type, or None.
        """
        return None

    def _seam_base_type(self) -> type[T] | None:
        """
        Return the domain base type whose non-required reference parameters are construction seams.

        A base can declare a non-required registry reference that it only validates
        and discards, so subclasses share one construction path for forwarding that
        value (e.g. ``Converter.converter_target``). Such a parameter is not a
        build input of a subclass that does not declare it itself, so the derived
        contract, the metadata, and ``create_instance`` exclude it (see
        ``resolution.derive_parameters``). A required reference the base declares
        is kept: the base's own construction needs it supplied.

        Returns:
            type[T] | None: The seam base type, or None when this registry has none.
        """
        return None

    def _get_registry_name(self, cls: type[T]) -> str:
        """
        Get the catalog name for a class.

        Component classes are referenced by their exact class name (e.g.
        ``"OpenAIChatTarget"``). Registries whose names follow a different scheme
        (e.g. snake_case filenames or dotted paths) override this.

        Args:
            cls (type[T]): The class to get a name for.

        Returns:
            str: The class name.
        """
        return cls.__name__

    def _validate_class(self, cls: type[T]) -> None:
        """
        Verify the registry can describe and build a class.

        Derives the class's ``Parameter`` contract (raising if its constructor
        cannot be introspected) and checks that every reference parameter maps to a
        registry the resolver knows how to query. This is the registration gate: a
        class whose build contract does not line up with a resolvable reference
        fails fast at ``register_class`` time instead of erroring only at build time.

        Args:
            cls (type[T]): The class to validate.

        Raises:
            ValueError: If the constructor cannot be introspected or a reference
                parameter has no registry wired for its component type.
        """
        # Derived here only to validate references; the metadata cache derives the
        # contract again lazily in _build_metadata. The two happen at different
        # lifecycle stages (register vs. first metadata access), and derivation is
        # cheap, so the small duplication is deliberate rather than worth caching.
        parameters = self._derive_parameters(cls)
        for param in parameters:
            if param.reference is not None and not self._is_component_type_resolvable(param.reference.component_type):
                raise ValueError(
                    f"{cls.__name__}: reference parameter '{param.name}' has no registry wired for component type "
                    f"'{param.reference.component_type}'."
                )

    @staticmethod
    def _is_component_type_resolvable(component_type: ComponentType) -> bool:
        """
        Return whether a registry is wired to resolve references of ``component_type``.

        This is the registration-time gate: a reference parameter whose component
        type has no paired registry can never be resolved by name and should fail
        fast at ``register_class`` time instead of erroring only at build time.

        Args:
            component_type (ComponentType): The referenced component family.

        Returns:
            bool: True when references of ``component_type`` can be resolved by name.
        """
        from pyrit.registry.resolution import _registry_getter_for_component_type

        return _registry_getter_for_component_type(component_type) is not None

    def register_class(self, cls: type[T], *, name: str | None = None) -> None:
        """
        Add a class to the catalog after validating it.

        Registers a class *type* (not an instance) so the registry knows it exists
        and can later build instances of it via ``create_instance``. The class is
        validated by ``_validate_class`` before being stored, so the catalog never
        holds a class whose build contract cannot be resolved.

        Args:
            cls (type[T]): The class to register.
            name (str | None): Optional custom catalog name. If not provided, it is
                derived via ``_get_registry_name``.

        Raises:
            ValueError: If the class fails validation.
        """
        with self._catalog_lock:
            if name is None:
                name = self._get_registry_name(cls)
            self._validate_class(cls)
            if current_registration_origin() is RegistryEntryOrigin.TEMPORARY and not self._discovering:
                # A class a scan's launch scripts add, or put in place of another, is gone after a restart.
                # The classes discovery finds come back, so they are found first.
                self._ensure_discovered()
                if self._classes.get(name) is not cls:
                    self._temporary_class_names.add(name)
            self._classes[name] = cls
            self._metadata_cache = None
            self._catalog_version += 1

    def is_temporary_class(self, name: str) -> bool:
        """
        Return whether a scan's launch scripts added the class under this name, so it's gone after a restart.

        Args:
            name (str): The catalog name.

        Returns:
            bool: True for a class a scan's launch scripts added, or put in place of another one.
        """
        with self._catalog_lock:
            return name in self._temporary_class_names

    def get_class(self, name: str) -> type[T]:
        """
        Get a registered class by name.

        Args:
            name (str): The catalog name.

        Returns:
            type[T]: The registered class (the class itself, not an instance).

        Raises:
            KeyError: If the name is not registered.
        """
        with self._catalog_lock:
            self._ensure_discovered()
            cls = self._classes.get(name)
            if cls is None:
                available = ", ".join(self.get_class_names())
                raise KeyError(f"'{name}' not found in registry. Available: {available}")
            return cls

    def get_class_names(self) -> list[str]:
        """
        Get a sorted list of all registered catalog names.

        Returns:
            list[str]: Sorted catalog names.
        """
        with self._catalog_lock:
            self._ensure_discovered()
            return sorted(self._classes.keys())

    def _ensure_metadata(self) -> dict[str, MetadataT]:
        """
        Build (once) and return the metadata cache keyed by catalog name.

        Building metadata re-derives every registered class's build contract (the
        same introspection cost as discovery) and can take a while for a large
        catalog. That work runs with ``_catalog_lock`` released so it never parks
        concurrent catalog reads (``__contains__``, ``get_class``, ...) — those
        only need the lock for a quick dict lookup. ``_metadata_build_lock`` still
        makes concurrent metadata callers single-flight onto one build, and the
        ``_catalog_version`` stamp detects a registration that lands mid-build so a
        stale snapshot is never cached over a newer one; the build simply retries.

        Returns:
            dict[str, MetadataT]: Metadata for every registered class, keyed by name.
        """
        with self._catalog_lock:
            self._ensure_discovered()
            if self._metadata_cache is not None:
                return self._metadata_cache

        with self._metadata_build_lock:
            while True:
                with self._catalog_lock:
                    if self._metadata_cache is not None:
                        return self._metadata_cache
                    classes_snapshot = dict(self._classes)
                    version = self._catalog_version

                built = {name: self._build_metadata(name, cls) for name, cls in sorted(classes_snapshot.items())}

                with self._catalog_lock:
                    if self._metadata_cache is not None:
                        return self._metadata_cache
                    if self._catalog_version == version:
                        self._metadata_cache = built
                        return self._metadata_cache
                    # A registration landed mid-build; retry with a fresh snapshot.

    def get_all_registered_class_metadata(
        self,
        *,
        include_filters: dict[str, object] | None = None,
        exclude_filters: dict[str, object] | None = None,
    ) -> list[MetadataT]:
        """
        List metadata for all registered classes, optionally filtered.

        Supports filtering on any metadata property:

        - Simple types (str, int, bool): exact match.
        - Sequence types (list, tuple): checks if the filter value is contained.

        Args:
            include_filters (dict[str, object] | None): Filters that items must match
                (AND logic). Keys are metadata property names.
            exclude_filters (dict[str, object] | None): Filters that exclude an item
                when matched. Keys are metadata property names.

        Returns:
            list[MetadataT]: Metadata describing each registered class (filtered).
        """
        metadata = list(self._ensure_metadata().values())
        if not include_filters and not exclude_filters:
            return metadata

        return [
            m for m in metadata if _matches_filters(m, include_filters=include_filters, exclude_filters=exclude_filters)
        ]

    def get_registered_class_metadata(self, name: str) -> MetadataT | None:
        """
        Get the metadata for a single registered class by name.

        Args:
            name (str): The catalog name.

        Returns:
            MetadataT | None: The metadata, or None if the name is not registered.
        """
        return self._ensure_metadata().get(name)

    def get_class_metadata(self, cls: type[T]) -> MetadataT:
        """
        Build metadata for any class (registered or not).

        Derives the catalog name via ``_get_registry_name`` and builds a fresh
        descriptor. Useful for describing a class without registering it.

        Args:
            cls (type[T]): The class to describe.

        Returns:
            MetadataT: The metadata descriptor for the class.
        """
        return self._build_metadata(self._get_registry_name(cls), cls)

    def create_instance(self, name: str, **kwargs: object) -> T:
        """
        Build a configured instance by class name.

        Looks up the catalogued class, resolves the given arguments via
        ``resolve_constructor_args`` (coerce simple strings, resolve registry
        references by name, raise on unknown params), and constructs the object.

        Args:
            name (str): The catalog name to build.
            **kwargs (object): Constructor arguments (simple values or registry
                names for reference parameters).

        Returns:
            T: The constructed instance.

        Raises:
            KeyError: If the name is not registered.
            ValueError: If an argument is not a valid constructor parameter, a
                registry reference cannot be resolved, or a value cannot be coerced.
        """
        cls = self.get_class(name)
        resolved = resolve_constructor_args(
            cls=cls,
            raw_args=dict(kwargs),
            identifier_type=self._identifier_type(),
            seam_base_type=self._seam_base_type(),
        )
        return cls(**resolved)

    def create_instance_from_external_input(
        self, name: str, *, params: Mapping[str, object], allowed_path_params: frozenset[str] = frozenset()
    ) -> T:
        """
        Build a configured instance from external input such as a REST or CLI request.

        Unlike ``create_instance``, which serves in-process callers that may pass any
        Python object, this accepts only parameters with ``Parameter.is_external_input``
        and registry references given by name. A parameter that can name a server file
        or folder is accepted only when the caller lists it in ``allowed_path_params``
        after making it safe. Anything else is rejected before construction; the
        constructor still validates the values it receives.

        Args:
            name (str): The catalog name to build.
            params (Mapping[str, object]): Constructor arguments from the external caller.
            allowed_path_params (frozenset[str]): Parameters that can name a server file
                or folder but that the caller has made safe. Defaults to none.

        Returns:
            T: The constructed instance.

        Raises:
            KeyError: If the name is not registered.
            ValueError: If an argument is not a valid constructor parameter or not an
                external input, names a server file or folder without being allowed, a
                registry reference cannot be resolved, a value cannot be coerced, or a
                constructor parameter without a default is missing.
            TypeError: If the constructor call fails with a TypeError for another reason.
        """
        cls = self.get_class(name)
        resolved = resolve_constructor_args(
            cls=cls,
            raw_args=dict(params),
            identifier_type=self._identifier_type(),
            external_input=True,
            seam_base_type=self._seam_base_type(),
            allowed_path_params=allowed_path_params,
        )
        try:
            with keep_unset(class_type=cls, parameter_names=None if self._external_input_skips_defaults else ()):
                return cls(**resolved)
        except TypeError as error:
            # A missing parameter fails here with a TypeError, which callers report as an internal error.
            missing = _missing_constructor_arguments(cls, error=error, supplied=resolved)
            if not missing:
                raise
            raise ValueError(f"'{cls.__name__}' is missing required parameter(s): {', '.join(missing)}") from error

    def __contains__(self, name: str) -> bool:
        """
        Check if a name is registered.

        Returns:
            bool: True if the name is registered, False otherwise.
        """
        with self._catalog_lock:
            self._ensure_discovered()
            return name in self._classes

    def __len__(self) -> int:
        """
        Get the count of registered classes.

        Returns:
            int: The number of registered classes.
        """
        with self._catalog_lock:
            self._ensure_discovered()
            return len(self._classes)

    def __iter__(self) -> Iterator[str]:
        """
        Iterate over registered names.

        Returns:
            Iterator[str]: An iterator over sorted registered names.
        """
        return iter(self.get_class_names())


class InstanceHoldingRegistry(Registry[InstanceT, MetadataT]):
    """
    Registry that builds classes and stores named, configured instances.

    Extends the class-catalog and construction behavior of ``Registry`` with a
    typed ``instances`` container. This keeps construction on the owning component
    registry while ``InstanceRegistry`` remains responsible only for storing and
    retrieving already-built objects.

    Type Parameters:
        InstanceT: The identifiable component type that this registry builds and stores.
        MetadataT: The metadata dataclass for buildable classes.
    """

    def __init__(
        self,
        *,
        lazy_discovery: bool = True,
        reserved_instance_names: set[str] | frozenset[str] | None = None,
    ) -> None:
        """
        Initialize the class catalog and typed instance container.

        Args:
            lazy_discovery (bool): If True, class discovery is deferred until first
                access. If False, discovery runs immediately.
            reserved_instance_names (set[str] | frozenset[str] | None): Names that
                cannot be used for stored instances.
        """
        super().__init__(lazy_discovery=lazy_discovery)
        identifier_type = self._identifier_type()
        component_type = identifier_type.component_type if identifier_type is not None else None
        self.instances: InstanceRegistry[InstanceT] = DefaultInstanceRegistry(
            instance_type=self._base_type,
            reserved_names=reserved_instance_names,
            entry_kind=component_type.value if component_type is not None else "entry",
        )

    def create_named_instance(
        self,
        *,
        name: str,
        type_name: str,
        params: Mapping[str, object] | None = None,
        registry_metadata: dict[str, Any] | None = None,
        external_input: bool = False,
        allowed_path_params: frozenset[str] = frozenset(),
        private: bool | None = None,
    ) -> InstanceT:
        """
        Build and store a configured instance under an explicit name, recording the caller in scope as its creator.

        An instance built from the caller's private entries is private too, so a shared component never
        uses a private one.

        Args:
            name (str): The unique instance name.
            type_name (str): The registered class name to build.
            params (Mapping[str, object] | None): Constructor arguments.
            registry_metadata (dict[str, Any] | None): Per-entry metadata to store
                with the instance.
            external_input (bool): Whether ``params`` come from an external caller, in which
                case the instance is built with ``create_instance_from_external_input``.
                Defaults to False.
            allowed_path_params (frozenset[str]): External parameters that can name a
                server file or folder but that the caller has made safe. Defaults to none.
            private (bool | None): Whether only the caller can see and use the instance, or None to make it
                private only when it is built on the caller's private entries. Defaults to None.

        Returns:
            InstanceT: The constructed and registered instance.

        Raises:
            ValueError: If ``private`` is False but the instance is built on the caller's private entries.
            PermissionError: If ``private`` is True and no caller is in scope.
        """
        self.instances.validate_name_available(name)
        args = dict(params) if params is not None else {}
        with record_private_references() as references:
            instance = (
                self.create_instance_from_external_input(
                    type_name, params=args, allowed_path_params=allowed_path_params
                )
                if external_input
                else self.create_instance(type_name, **args)
            )
        metadata = {
            **(registry_metadata or {}),
            **creator_metadata(name=name, requested_private=private, private_references=references),
        }
        self.instances.register(instance, name=name, metadata=metadata)
        return instance

    def resolve_source(self, *, name: str, identifier_hash: str) -> InstanceT:
        """
        Resolve an unchanged source, allowing only an unambiguous rename.

        Only sources the caller in scope may see are found, and each is looked up by name, so a
        build that uses a private source records it.

        Returns:
            InstanceT: The matching registered source.

        Raises:
            ValueError: If the source is missing, changed, or ambiguous.
        """
        source = self.instances.get(name)
        if source is not None:
            if source.get_identifier().hash != identifier_hash:
                raise ValueError(f"Source instance '{name}' has changed")
            return source
        matches = [
            entry.name
            for entry in self.instances.get_all_instances()
            if entry.instance.get_identifier().hash == identifier_hash
        ]
        renamed = self.instances.get(matches[0]) if len(matches) == 1 else None
        if renamed is None or renamed.get_identifier().hash != identifier_hash:
            raise ValueError(f"Source instance '{name}' is missing or ambiguous")
        return renamed

    def get_reconstruction_parameters(self, source: InstanceT) -> dict[str, object]:
        """
        Select declared constructor inputs from an opt-in source.

        Returns:
            dict[str, object]: Independent input containers with shared live dependencies.

        Raises:
            ValueError: If the source does not support reconstruction.
        """
        if not isinstance(source, Reconstructable):
            raise ValueError(f"{type(source).__name__} does not support reconstruction")
        inputs = source.get_reconstruction_parameters()
        parameters = derive_parameters(
            cls=type(source),
            identifier_type=self._identifier_type(),
            seam_base_type=self._seam_base_type(),
        )
        retained = getattr(source, "_reconstruction_parameters", {})
        unsupported = set(retained) - {parameter.name for parameter in parameters}
        if unsupported:
            raise ValueError(f"The source uses undeclared constructor inputs: {', '.join(sorted(unsupported))}")
        from pyrit.common.constructor_capture import copy_constructor_inputs

        return {
            parameter.name: copy_constructor_inputs(inputs[parameter.name])
            for parameter in parameters
            if parameter.name in inputs
        }

    def recreate_instance(
        self,
        *,
        source: InstanceT,
        params: Mapping[str, object],
        external_input: bool = False,
        allowed_path_params: frozenset[str] = frozenset(),
    ) -> InstanceT:
        """
        Build an independent component; never change or register the source.

        Args:
            source (InstanceT): The registered component to copy.
            params (Mapping[str, object]): Constructor overrides.
            external_input (bool): Whether ``params`` come from an external caller.
                Defaults to False.
            allowed_path_params (frozenset[str]): External overrides that can name a
                server file or folder but that the caller has made safe. Defaults to none.

        Returns:
            InstanceT: The new component, owned by the caller.

        Raises:
            ValueError: If overrides are unknown, external overrides set a connection setting the
                source's class keeps for copies, or the source class is unavailable.
        """
        inputs = self.get_reconstruction_parameters(source)
        raw_params = dict(params)
        parameters = derive_parameters(
            cls=type(source),
            identifier_type=self._identifier_type(),
            seam_base_type=self._seam_base_type(),
        )
        by_name = {parameter.name: parameter for parameter in parameters}
        unknown = set(raw_params) - set(by_name)
        if unknown:
            raise ValueError(f"Unknown constructor parameters: {', '.join(sorted(unknown))}")
        # An empty string is a cleared reference, not a value to look up. Resolving
        # would drop the key, which lets the source input reappear in the merge
        # below; remove it from the retained inputs so the constructor default
        # (including an apply_defaults-registered one) applies instead.
        cleared = {name for name, value in raw_params.items() if value == "" and by_name[name].reference is not None}
        if cleared:
            inputs = {name: value for name, value in inputs.items() if name not in cleared}
        if external_input:
            raw_params = resolve_constructor_args(
                cls=type(source),
                raw_args=raw_params,
                identifier_type=self._identifier_type(),
                external_input=True,
                seam_base_type=self._seam_base_type(),
                allowed_path_params=allowed_path_params,
            )
            # A copy keeps where its source sends requests and how it signs in, so a credential
            # can't be pointed at a different endpoint. Any value is refused, even the source's own.
            locked = sorted(name for name in params if by_name[name].copy_locked)
            if locked:
                raise ValueError(
                    f"A copy keeps its source's connection settings, so it can't set {', '.join(locked)}. "
                    "Create a new one to use different settings."
                )
            from pyrit.models import SeedPrompt

            for name, value in raw_params.items():
                source_prompt = inputs.get(name)
                if (
                    isinstance(params.get(name), str)
                    and isinstance(source_prompt, SeedPrompt)
                    and isinstance(value, SeedPrompt)
                ):
                    raw_params[name] = source_prompt.model_copy(
                        update={"value": value.value, "is_jinja_template": True, "parameters": value.parameters}
                    )
        with self._catalog_lock:
            self._ensure_discovered()
            names = sorted(name for name, cls in self._classes.items() if cls is type(source))
        if not names:
            raise ValueError("The source component's class is no longer registered")
        # A default registered after the source was built must not change what the source left unset, or
        # fill in what code clears with None. External input clears a value to get the current default, unless
        # this registry gives external input none.
        unset = {name for name, value in inputs.items() if value is None} - set(raw_params)
        if not external_input:
            unset |= {name for name, value in raw_params.items() if value is None}
        skips_defaults = external_input and self._external_input_skips_defaults
        with keep_unset(class_type=type(source), parameter_names=None if skips_defaults else unset):
            instance = self.create_instance(names[0], **{**inputs, **raw_params})
        if isinstance(instance, ReconstructionContext):
            instance.attach_reconstruction_source(source)
        return instance


class ParamBagRegistry(Registry[ConfigurableT, MetadataT]):
    """
    Registry whose components carry a parameter bag populated post-construction.

    Extends the base ``Registry`` (catalog + ``create_instance`` from a flat arg
    dict) with the shared ``create → set-parameters`` lifecycle prefix used by the
    registries whose component type supports ``set_params_from_args`` (``Scenario``,
    ``PyRITInitializer``). The component type parameter is bound to
    ``SupportsParamBag``, so ``_create_and_configure`` is type-safe without a cast.

    Subclasses layer the diverging *post*-configure step on top:
    ``ScenarioRegistry`` initializes, ``InitializerRegistry`` validates.
    """

    def _create_and_configure(
        self,
        name: str,
        *,
        params: dict[str, Any] | None = None,
        constructor_kwargs: dict[str, Any] | None = None,
    ) -> ConfigurableT:
        """
        Build an instance and, when params are supplied, populate its parameter bag.

        Shared ``create → set-parameters`` prefix behind the domain registries'
        public lifecycle methods (``ScenarioRegistry.create_and_prepare_runner_async``
        and ``InitializerRegistry.create_and_configure``): both construct the
        instance, then route parameters through the same
        ``set_params_from_args(args=...)`` entry point. They differ only in what
        happens *after* — initialize vs validate — which stays in the subclass.

        Args:
            name (str): The registry name of the class to build.
            params (dict[str, Any] | None): Parameters to set via
                ``set_params_from_args``. When ``None`` the step is skipped and the
                instance keeps its constructor defaults; an empty dict still calls
                ``set_params_from_args`` so declared defaults are injected.
            constructor_kwargs (dict[str, Any] | None): Extra constructor arguments
                forwarded to ``create_instance`` (e.g. ``scenario_result_id``).

        Returns:
            ConfigurableT: The constructed, parameterized instance. The caller owns
            any further lifecycle steps (initialize / validate).
        """
        instance = self.create_instance(name, **(constructor_kwargs or {}))
        if params is not None:
            instance.set_params_from_args(args=params)
        return instance
