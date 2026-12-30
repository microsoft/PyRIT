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
    PYRIT_SQL_DATABASE_NAME PYRIT_KEY_VAULT_RESOURCE_ID PYRIT_ENV_SECRET_NAME PYRIT_STAGE_TIMEOUT_MINUTES
  validate_optional_values PYRIT_ALLOWED_CLIENT_CIDR PYRIT_CONFIG_FILE_URI PYRIT_CONFIG_SEED_URI
  if [[ ! "$PYRIT_STAGE_TIMEOUT_MINUTES" =~ ^[1-9][0-9]{0,3}$ ]]; then
    deployment_error "Invalid stage timeout: PYRIT_STAGE_TIMEOUT_MINUTES must be a whole number of minutes"
  fi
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

require_database_job_idle() {
  # A canceled deployment does not stop the job execution it started, so a migration can still be running.
  local outcome="$1" job_name="$PYRIT_APP_NAME-migrate" job_count executions active
  if ! job_count=$(az containerapp job list --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" \
    --query "length([?name=='$job_name'])" -o tsv) || [[ ! "$job_count" =~ ^[01]$ ]]; then
    deployment_error "Could not confirm whether database job $job_name exists; $outcome"
  fi
  [[ "$job_count" == 1 ]] || return 0
  if ! executions=$(az containerapp job execution list \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" -o json) ||
    ! active=$(jq -er '
      if type == "array" and all(.[]; (.name | type) == "string" and .name != ""
        and (.properties.status | type) == "string")
      then [.[] | select(.properties.status | IN("Succeeded", "Failed", "Stopped", "Degraded") | not) | .name]
        | join(" ")
      else error("Incomplete database job execution state") end' <<< "$executions"); then
    deployment_error "Could not confirm that database job $job_name has no running execution; $outcome"
  fi
  if [[ -n "$active" ]]; then
    deployment_error "Database job execution $active is still running, possibly from a canceled deployment that may have stopped the app; wait for it to finish before retrying (it was not stopped); $outcome"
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
  require_database_job_idle "this deployment did not stop or deploy the app"
  az deployment group create \
    --name "$deployment_name" --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" \
    --template-file "$migration_template" --mode Incremental --parameters "${migration_parameters[@]}" -o none
}

start_database_job_execution() (
  set -euo pipefail
  local mode="$1" job_name="$PYRIT_APP_NAME-migrate" template_file arguments
  local outcome="this deployment did not stop or deploy the app"
  case "$mode" in
    check) arguments='["--check-only"]' ;;
    upgradable) arguments='["--check-upgradable"]' ;;
    rehearse) arguments=$(jq -cn --arg database "$rehearsal_database" '["--rehearsal-database", $database]') ;;
    migrate) arguments='[]' outcome="the app is stopped and was not deployed" ;;
    *) deployment_error "Unknown database job mode $mode" >&2 ;;
  esac
  require_database_job_idle "$outcome" >&2
  template_file=$(mktemp "$PYRIT_AGENT_TEMP_DIRECTORY/pyrit-database-job.XXXXXX") \
    || deployment_error "Could not create database job template" >&2
  trap 'rm -f -- "$template_file"' EXIT
  # Pin the execution to this deployment's image, even if another deployment has since updated the job.
  if ! az containerapp job show \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" \
    --query properties.template -o json | jq -e \
    --argjson arguments "$arguments" --arg immutable_image "$immutable_image" '
      if ([.containers[] | select(.name == "pyrit-migrate")] | length) != 1
        or ([.containers[] | select(.name == "pyrit-migrate" and .image == $immutable_image)] | length) != 1
      then error("Expected one pyrit-migrate container with this deployment image")
      else .containers |= map(
        if .name != "pyrit-migrate" then .
        elif $arguments == [] then del(.args)
        else .args = $arguments end)
      end' > "$template_file"; then
    deployment_error "Could not prepare the database job template with this deployment's image; $outcome" >&2
  fi
  az containerapp job start \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" --yaml "$template_file" --query name -o tsv
)

run_database_job() {
  local mode="$1" action poll_attempts
  case "$mode" in
    check) action="schema check" poll_attempts=${PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS:-30} ;;
    upgradable) action="revision check" poll_attempts=${PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS:-30} ;;
    # Half the migration's budget, so the migration has room to take twice as long on the live database.
    rehearse) action="migration rehearsal" poll_attempts=$((${PYRIT_MIGRATION_POLL_ATTEMPTS:-375} / 2)) ;;
    migrate) action="migration" poll_attempts=${PYRIT_MIGRATION_POLL_ATTEMPTS:-375} ;;
    *) deployment_error "Unknown database job mode $mode" ;;
  esac
  local job_name="$PYRIT_APP_NAME-migrate"
  local execution status="" attempt
  if ! execution=$(start_database_job_execution "$mode"); then
    deployment_error "Database $action job did not start"
  fi
  [[ -n "$execution" ]] || deployment_error "Database $action job did not start"
  for ((attempt = 1; attempt <= poll_attempts; attempt++)); do
    if ! status=$(az containerapp job execution show \
      --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" \
      --job-execution-name "$execution" --query properties.status -o tsv); then
      deployment_error "Could not read database $action execution $execution"
    fi
    echo "Database $action $execution: $status"
    case "$status" in
      Succeeded) return 0 ;;
      Failed)
        case "$mode" in
          check)
            echo "Schema check failed; checking that this image can upgrade the database"
            return 1
            ;;
          upgradable)
            deployment_error "Database revision check $execution failed; migrating with this image cannot fix the schema (see the job logs). The app was not stopped or deployed"
            ;;
          rehearse)
            deployment_error "Database migration rehearsal $execution failed on a copy of the database (see the job logs); the app was not stopped or deployed"
            ;;
        esac
        deployment_error "Database migration $execution ended with status $status; the app is stopped and was not deployed"
        ;;
      Stopped | Degraded)
        deployment_error "Database $action $execution ended with status $status; deployment was not continued"
        ;;
    esac
    sleep "${PYRIT_MIGRATION_POLL_SECONDS:-20}"
  done
  local outcome="deployment was not continued"
  case "$mode" in
    migrate) outcome="the app is stopped and was not deployed" ;;
    rehearse) outcome="the app was not stopped or deployed" ;;
  esac
  if ! az containerapp job stop \
    --resource-group "$PYRIT_DEPLOYMENT_RESOURCE_GROUP" --name "$job_name" \
    --job-execution-name "$execution" -o none; then
    deployment_error "Database $action $execution did not finish in time and could not be stopped; its state is unknown and it may still be running. Confirm it has stopped before retrying; $outcome"
  fi
  deployment_error "Database $action $execution did not finish in time and was stopped; $outcome"
}

schema_is_current() {
  run_database_job check
}

ensure_schema_upgradable() {
  run_database_job upgradable
}

run_database_migration() {
  run_database_job migrate
}

# Rehearse the migration on a copy of the database, so a migration that fails or outlasts its budget stops the
# deployment while the app still serves.
rehearse_database_migration() {
  local server_id status=0
  if ! server_id=$(az sql server list \
    --query "[?fullyQualifiedDomainName=='$PYRIT_SQL_SERVER_FQDN'].id | [0]" -o tsv) ||
    [[ ! "$(lowercase "$server_id")" =~ ^/subscriptions/$expected_subscription/resourcegroups/[^/]+/providers/microsoft\.sql/servers/[^/]+$ ]]; then
    deployment_error "Could not find SQL server $PYRIT_SQL_SERVER_FQDN in this subscription to copy the database; the app was not stopped or deployed"
  fi
  rehearsal_database="$PYRIT_SQL_DATABASE_NAME-migration-rehearsal"
  # A canceled deployment can leave its copy behind.
  delete_rehearsal_database "$server_id"
  echo "Copying $PYRIT_SQL_DATABASE_NAME to $rehearsal_database to rehearse the migration"
  # On the same server and without --backup-storage-redundancy, which keeps the source's, a Hyperscale copy is made
  # from storage snapshots rather than by copying the data.
  if ! az sql db copy --ids "$server_id/databases/$PYRIT_SQL_DATABASE_NAME" --dest-name "$rehearsal_database" -o none; then
    delete_rehearsal_database "$server_id"
    deployment_error "Could not copy $PYRIT_SQL_DATABASE_NAME to rehearse the migration; the app was not stopped or deployed"
  fi
  (run_database_job rehearse) || status=$?
  delete_rehearsal_database "$server_id"
  ((status == 0)) || exit "$status"
}

delete_rehearsal_database() {
  if ! az sql db delete --ids "$1/databases/$rehearsal_database" --yes -o none; then
    echo "##vso[task.logissue type=warning]Could not delete the migration rehearsal database $rehearsal_database. Delete it by hand: a later deployment deletes it only when it rehearses another migration"
  fi
}

# A stage timeout after the app stops would leave it stopped, so stop it only while the time left covers the
# migration's full polling budget and 30 minutes for the polls' Azure calls, the steps before this script, and stopping
# and deploying the app.
require_time_to_migrate() {
  local needed_seconds=$((${PYRIT_MIGRATION_POLL_ATTEMPTS:-375} * ${PYRIT_MIGRATION_POLL_SECONDS:-20} + 1800))
  local remaining_seconds=$((PYRIT_STAGE_TIMEOUT_MINUTES * 60 - SECONDS))
  if ((remaining_seconds < needed_seconds)); then
    deployment_error "The stage has $((remaining_seconds / 60)) minutes left, but the migration and app deployment can take $((needed_seconds / 60)); the app was not stopped or deployed"
  fi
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
  if schema_is_current; then
    echo "Schema is current; deploying without stopping the app"
  else
    ensure_schema_upgradable
    rehearse_database_migration
    require_time_to_migrate
    echo "This image can upgrade the database; migrating with the app stopped"
    app_stopped=true
    stop_app
    run_database_migration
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
