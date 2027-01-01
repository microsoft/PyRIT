# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Length and size limits for request values that more than one API layer validates."""

MAX_ITEMS = 100
MAX_SEED_GROUPS = 1_000
"""The most seed groups a run lists or generates."""
MAX_IDENTIFIER_LENGTH = 256
MAX_LABEL_KEY_LENGTH = 128
MAX_LABEL_VALUE_LENGTH = 1_024
MAX_TEXT_LENGTH = 100_000
MAX_CURSOR_LENGTH = 1_024
MAX_DATASET_NAME_LENGTH = 256
