#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

source "${BASH_SOURCE[0]%/*}/deployment_common.sh"

validate_app_inputs() {
  validate_common_inputs
  if ((${#PYRIT_APP_NAME} > 24)); then
    deployment_error "PYRIT_APP_NAME must have 24 characters or fewer for the migration job name"
  fi
  require_values PYRIT_CONTAINER_IMAGE PYRIT_ENTRA_TENANT_ID PYRIT_ENTRA_CLIENT_ID \
    PYRIT_ALLOWED_GROUP_OBJECT_IDS PYRIT_ADMIN_GROUP_OBJECT_ID PYRIT_SQL_SERVER_FQDN \
    PYRIT_SQL_DATABASE_NAME PYRIT_KEY_VAULT_RESOURCE_ID PYRIT_ENV_SECRET_NAME
  validate_optional_values PYRIT_ALLOWED_CLIENT_CIDR PYRIT_CONFIG_FILE_URI PYRIT_CONFIG_SEED_URI
  if [[ -n "${PYRIT_ALLOWED_CLIENT_CIDR:-}" ]]; then
    deployment_error "Front Door cannot use an ACA client CIDR restriction because ACA sees Front Door backend IPs, not client IPs; leave PYRIT_ALLOWED_CLIENT_CIDR empty"
  fi
  local normalized_key_vault_resource_id
  normalized_key_vault_resource_id=$(lowercase "$PYRIT_KEY_VAULT_RESOURCE_ID")
  if [[ ! "$normalized_key_vault_resource_id" =~ ^/subscriptions/($guid_pattern)/resourcegroups/[^/]+/providers/microsoft\.keyvault/vaults/[a-z0-9-]{3,24}$ ]] \
    || [[ "${BASH_REMATCH[1]}" != "$expected_subscription" ]]; then
    deployment_error "Key Vault resource ID is not canonical or is in another subscription"
  fi
  if [[ ! "$PYRIT_SQL_SERVER_FQDN" =~ ^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.database\.windows\.net$ ||
    ! "$PYRIT_ENV_SECRET_NAME" =~ ^[a-zA-Z0-9-]{1,127}$ ]]; then
    deployment_error "Invalid SQL FQDN or Key Vault secret name"
  fi
  # The seed location is empty unless pyritConfigSeedUri is set; see app_inputs.py.
  local seed_location
  if ! seed_location=$(python3 "$PYRIT_SOURCE_DIRECTORY/infra/pipelines/app_inputs.py" \
    --tenant-id="$PYRIT_ENTRA_TENANT_ID" --client-id="$PYRIT_ENTRA_CLIENT_ID" \
    --allowed-group-ids="$PYRIT_ALLOWED_GROUP_OBJECT_IDS" --admin-group-id="$PYRIT_ADMIN_GROUP_OBJECT_ID" \
    --config-uri="${PYRIT_CONFIG_FILE_URI:-}" --seed-uri="${PYRIT_CONFIG_SEED_URI:-}" \
    --source-branch="${PYRIT_SOURCE_BRANCH:-}"); then
    deployment_error "$seed_location"
  fi
  config_seed=()
  [[ -z "$seed_location" ]] || IFS=$'\t' read -r -a config_seed <<< "$seed_location"
  validate_immutable_image "$PYRIT_CONTAINER_IMAGE"
}

# Copy the deployed branch's seed over the folder that holds pyritConfigFileUri, so configuration edits
# saved in the GUI last only until the next deployment.
reset_configuration_from_seed() {
  [[ -n "${PYRIT_CONFIG_SEED_URI:-}" ]] || return 0
  local seed_account=${config_seed[0]} seed_container=${config_seed[1]} seed_folder=${config_seed[2]}
  local config_account=${config_seed[3]} config_container=${config_seed[4]} config_folder=${config_seed[5]}
  local config_name=${config_seed[6]} seed_directory
  seed_directory=$(mktemp -d "$PYRIT_AGENT_TEMP_DIRECTORY/pyrit-config-seed.XXXXXX")
  az storage blob download-batch --auth-mode login --account-name "$seed_account" --source "$seed_container" \
    --pattern "$seed_folder/*" --destination "$seed_directory" --only-show-errors -o none
  if [[ ! -f "$seed_directory/$seed_folder/$config_name" ]]; then
    rm -rf -- "$seed_directory"
    deployment_error "The config seed has no $config_name for this branch at $seed_container/$seed_folder"
  fi
  # Overwrite first and then delete only what the seed lacks, so a failed upload never leaves the folder empty.
  az storage blob upload-batch --auth-mode login --account-name "$config_account" --destination "$config_container" \
    --destination-path "$config_folder" --source "$seed_directory/$seed_folder" --overwrite --only-show-errors -o none
  local config_blobs blob_name
  config_blobs=$(az storage blob list --auth-mode login --account-name "$config_account" \
    --container-name "$config_container" --prefix "$config_folder/" --num-results '*' --query '[].name' -o tsv)
  while IFS= read -r blob_name; do
    [[ -z "$blob_name" || -e "$seed_directory/$seed_folder/${blob_name#"$config_folder"/}" ]] && continue
    az storage blob delete --auth-mode login --account-name "$config_account" --container-name "$config_container" \
      --name "$blob_name" --only-show-errors -o none
  done <<< "$config_blobs"
  rm -rf -- "$seed_directory"
  echo "Reset $config_container/$config_folder from the $seed_container/$seed_folder seed"
}

read_app_access_mode() {
  expected_public_access=$(jq -r '.publicNetworkAccess' <<< "$existing_environment")
  local front_door_count
  front_door_count=$(az resource list \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" \
    --resource-type Microsoft.Cdn/profiles --name "$PYRIT_APP_NAME-afd" --query 'length(@)' -o tsv)
  case "$front_door_count" in
    0) enable_front_door=false ;;
    1) enable_front_door=true ;;
    *) deployment_error "Could not identify the existing Front Door profile" ;;
  esac
  if [[ "$expected_public_access" == "Disabled" && "$enable_front_door" != "true" ]]; then
    deployment_error "Private ACA access requires the existing Front Door profile"
  fi
}

build_app_parameters() {
  template_file="$PYRIT_SOURCE_DIRECTORY/infra/application.bicep"
  deployment_name="pyrit-$PYRIT_SLOT-$PYRIT_BUILD_ID-app"
  parameters=(
    "appName=$PYRIT_APP_NAME"
    "containerImage=$immutable_image"
    "entraTenantId=$PYRIT_ENTRA_TENANT_ID"
    "entraClientId=$PYRIT_ENTRA_CLIENT_ID"
    "allowedGroupObjectIds=$PYRIT_ALLOWED_GROUP_OBJECT_IDS"
    "adminGroupObjectId=$PYRIT_ADMIN_GROUP_OBJECT_ID"
    "allowedCidr=${PYRIT_ALLOWED_CLIENT_CIDR:-}"
    "sqlServerFqdn=$PYRIT_SQL_SERVER_FQDN"
    "sqlDatabaseName=$PYRIT_SQL_DATABASE_NAME"
    "keyVaultResourceId=$PYRIT_KEY_VAULT_RESOURCE_ID"
    "acrResourceId=$PYRIT_ACR_RESOURCE_ID"
    "existingManagedIdentityResourceId=$PYRIT_MANAGED_IDENTITY_RESOURCE_ID"
    "enableOtel=$PYRIT_ENABLE_OTEL"
    "envSecretName=$PYRIT_ENV_SECRET_NAME"
    "pyritConfigFileUri=${PYRIT_CONFIG_FILE_URI:-}"
    "enableFrontDoor=$enable_front_door"
    "requireCurrentSchema=true"
    "tags=$deployment_tags"
  )
}

stop_app() {
  local revisions revision replica_count active_count attempt
  revisions=$(az containerapp revision list \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME" --all -o json)
  local revision_names
  if ! revision_names=$(jq -er 'if type == "array" and length > 0 then .[].name else error("No revisions found") end' <<< "$revisions"); then
    deployment_error "Could not identify app revisions to stop"
  fi
  while IFS= read -r revision; do
    if jq -e --arg name "$revision" '.[] | select(.name == $name and .properties.active == true)' <<< "$revisions" > /dev/null; then
      echo "Stopping revision $revision"
      az containerapp revision deactivate \
        --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME" --revision "$revision" -o none
    fi
  done <<< "$revision_names"
  for ((attempt = 1; attempt <= ${PYRIT_STOP_POLL_ATTEMPTS:-60}; attempt++)); do
    if ! revisions=$(az containerapp revision list \
      --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME" --all -o json); then
      deployment_error "Could not read app revisions to confirm shutdown"
    fi
    local counts
    if ! counts=$(jq -er '
      if type == "array" and length > 0 and all(.[];
        (.properties.active | type) == "boolean" and
        (.properties.replicas | type) == "number" and
        .properties.replicas >= 0 and (.properties.replicas | floor) == .properties.replicas)
      then [([.[] | select(.properties.active)] | length), ([.[].properties.replicas] | add)] | @tsv
      else error("Incomplete revision shutdown state") end' <<< "$revisions"); then
      deployment_error "Could not confirm replica shutdown"
    fi
    read -r active_count replica_count <<< "$counts"
    [[ "$active_count" == "0" && "$replica_count" == "0" ]] && return 0
    echo "Waiting for app shutdown: $active_count active revisions, $replica_count replicas"
    sleep "${PYRIT_STOP_POLL_SECONDS:-5}"
  done
  deployment_error "App shutdown was not confirmed; the deployment was not continued"
}

start_unchanged_revision() {
  local latest_revision
  latest_revision=$(az containerapp show \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME" \
    --query properties.latestRevisionName -o tsv)
  if [[ "$latest_revision" == "$current_revision" ]]; then
    # A revision that kept running loaded its configuration before the seed reset. Stop it fully, so readiness
    # can only come from a replica started afterwards.
    if [[ -n "${PYRIT_CONFIG_SEED_URI:-}" && "${app_stopped:-false}" != true ]]; then
      echo "Stopping revision $current_revision so it starts with the seeded configuration"
      stop_app
    fi
    echo "App template is unchanged; starting revision $current_revision"
    az containerapp revision activate \
      --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME" --revision "$current_revision" -o none
  fi
}

prepare_database_migration() {
  local deployment_name="$deployment_name-migrate"
  local migration_template="$PYRIT_SOURCE_DIRECTORY/infra/migration.bicep"
  local migration_parameters=(
    "appName=$PYRIT_APP_NAME"
    "containerImage=$immutable_image"
    "existingManagedIdentityResourceId=$PYRIT_MANAGED_IDENTITY_RESOURCE_ID"
    "acrResourceId=$PYRIT_ACR_RESOURCE_ID"
    "sqlServerFqdn=$PYRIT_SQL_SERVER_FQDN"
    "sqlDatabaseName=$PYRIT_SQL_DATABASE_NAME"
    "keyVaultResourceId=$PYRIT_KEY_VAULT_RESOURCE_ID"
    "envSecretName=$PYRIT_ENV_SECRET_NAME"
    "pyritConfigFileUri=${PYRIT_CONFIG_FILE_URI:-}"
    "tags=$deployment_tags"
  )
  preview_deployment job "$migration_template" "${migration_parameters[@]}"
  assert_migration_job_idle --allow-missing
  az deployment group create \
    --name "$deployment_name" --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" \
    --template-file "$migration_template" --mode Incremental --parameters "${migration_parameters[@]}" -o none
}

assert_migration_job_idle() {
  local helper="${BASH_SOURCE[0]%/*}/validate_migration_job.py"
  local jobs presence executions
  if ! jobs=$(az containerapp job list --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" -o json); then
    deployment_error "Could not establish whether the migration job exists"
  fi
  if ! presence=$(python3 "$helper" job-presence --job-id "$expected_job_id" "$@" <<< "$jobs"); then
    deployment_error "Could not establish migration job provisioning state"
  fi
  [[ "$presence" != missing ]] || return 0
  if ! executions=$(az containerapp job execution list \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$PYRIT_APP_NAME-migrate" -o json); then
    deployment_error "Could not read migration job executions"
  fi
  if ! python3 "$helper" idle-executions <<< "$executions"; then
    deployment_error "Migration job is not confirmed idle; wait for its execution or investigate it without canceling it"
  fi
}

start_database_job_execution() (
  set -euo pipefail
  local mode="$1" job_name="$PYRIT_APP_NAME-migrate" template_file
  local helper="${BASH_SOURCE[0]%/*}/validate_migration_job.py"
  local job_args=(--resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name")
  case "$mode" in
    check | upgradable | upgrade-required | migrate) ;;
    *) deployment_error "Unknown database job mode $mode" >&2 ;;
  esac
  template_file=$(mktemp "$PYRIT_AGENT_TEMP_DIRECTORY/pyrit-migration.XXXXXX") \
    || deployment_error "Could not create database job template" >&2
  trap 'rm -f -- "$template_file"' EXIT
  if ! az containerapp job show "${job_args[@]}" --query properties.template -o json |
    python3 "$helper" prepare-template --image "$immutable_image" --mode "$mode" \
      --expected-server "$PYRIT_SQL_SERVER_FQDN" --expected-database "$PYRIT_SQL_DATABASE_NAME" > "$template_file"; then
    deployment_error "Could not prepare database job template" >&2
  fi
  assert_migration_job_idle >&2
  az containerapp job start "${job_args[@]}" --yaml "$template_file" --query name -o tsv
)

run_database_job() {
  local mode="$1" action poll_attempts
  case "$mode" in
    check) action="schema check" poll_attempts=${PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS:-30} ;;
    upgradable) action="revision check" poll_attempts=${PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS:-30} ;;
    upgrade-required) action="upgrade-required check" poll_attempts=${PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS:-30} ;;
    migrate) action="migration" poll_attempts=${PYRIT_MIGRATION_POLL_ATTEMPTS:-375} ;;
    *) deployment_error "Unknown database job mode $mode" ;;
  esac
  local job_name="$PYRIT_APP_NAME-migrate"
  local execution metadata result attempt
  if ! execution=$(start_database_job_execution "$mode"); then
    deployment_error "Database $action job did not start"
  fi
  [[ "$execution" =~ ^[a-zA-Z0-9._()-]+$ ]] || deployment_error "Database $action job returned an invalid execution name"
  local execution_id="$expected_job_id/executions/$execution"
  local helper="${BASH_SOURCE[0]%/*}/validate_migration_job.py"
  for ((attempt = 1; attempt <= poll_attempts; attempt++)); do
    if ! metadata=$(az containerapp job execution show \
      --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" \
      --job-execution-name "$execution" -o json); then
      deployment_error "Could not read database $action execution $execution"
    fi
    if ! result=$(python3 "$helper" execution-result --execution-id "$execution_id" \
      --image "$immutable_image" --mode "$mode" \
      --expected-server "$PYRIT_SQL_SERVER_FQDN" --expected-database "$PYRIT_SQL_DATABASE_NAME" <<< "$metadata"); then
      deployment_error "Database $action execution did not prove a safe result; deployment was not continued"
    fi
    echo "Database $action $execution: $result"
    case "$result" in
      succeeded) return 0 ;;
      failed)
        case "$mode" in
          check)
            echo "Schema check failed; checking that this image can upgrade the database"
            return 1
            ;;
          upgradable)
            deployment_error "Database revision check $execution failed; migrating with this image cannot fix the schema (see the job logs). The app was not stopped or deployed"
            ;;
          upgrade-required) return 1 ;;
        esac
        deployment_error "Database migration $execution failed; the app is stopped and was not deployed"
        ;;
      pending) ;;
      *) deployment_error "Unknown database $action result; deployment was not continued" ;;
    esac
    sleep "${PYRIT_MIGRATION_POLL_SECONDS:-20}"
  done
  local outcome="the app is stopped and was not deployed"
  [[ "$mode" == migrate ]] || outcome="deployment was not continued"
  if ! az containerapp job stop \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" \
    --job-execution-name "$execution" -o none; then
    deployment_error "Database $action $execution did not finish in time and could not be stopped; its state is unknown and it may still be running. Confirm it has stopped before retrying; $outcome"
  fi
  deployment_error "Database $action $execution did not finish in time and was stopped; $outcome"
}

warn_if_sql_public() {
  local sql_public_access
  sql_public_access=$(az sql server list \
    --query "[?fullyQualifiedDomainName=='$PYRIT_SQL_SERVER_FQDN'].publicNetworkAccess | [0]" -o tsv 2> /dev/null || true)
  if [[ "$sql_public_access" != "Disabled" ]]; then
    echo "##vso[task.logissue type=warning]SQL server $PYRIT_SQL_SERVER_FQDN public network access: ${sql_public_access:-unknown}. See infra/README.md SQL isolation."
  fi
}

main() {
  set -euo pipefail
  validate_app_inputs
  initialize_deployment_scope
  read_existing_topology
  read_app_access_mode
  build_app_parameters
  preview_deployment app "$template_file" "${parameters[@]}"
  # Before the migration, so it loads the new configuration and a missing seed stops nothing.
  reset_configuration_from_seed
  prepare_database_migration
  app_stopped=false
  if run_database_job check; then
    echo "Schema is current; deploying without stopping the app"
  else
    run_database_job upgradable
    run_database_job upgrade-required || deployment_error "A supported schema upgrade was not confirmed; the app was not stopped"
    echo "This image can upgrade the database; migrating with the app stopped"
    app_stopped=true
    stop_app
    run_database_job migrate
  fi
  az deployment group create \
    --name "$deployment_name" --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" \
    --template-file "$template_file" --mode Incremental --parameters "${parameters[@]}"
  start_unchanged_revision
  verify_readiness 300 "$expected_public_access" "$immutable_image"
  wait_for_runtime_readiness "$health_url" "$revision" 300
  warn_if_sql_public
  echo "Deployment healthy: $revision; verified $health_url; ACA public access: $expected_public_access; egress IPv4: $egress_ip"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
