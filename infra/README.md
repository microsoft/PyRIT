# CoPyRIT GUI — Azure Deployment

Deploy the CoPyRIT GUI as an Azure Container App with [MSAL](https://learn.microsoft.com/en-us/entra/msal/) PKCE authentication, managed identity, security response headers, and no secrets embedded in source or container images.

## Architecture

```mermaid
flowchart TB
  user["User browser"]
  cli["PyRIT CLI"]
  entra["Microsoft Entra ID"]
  msGraph["Microsoft Graph<br/>/me + /me/checkMemberGroups"]
  providers["External model providers"]

  subgraph azure["Azure subscription"]
    frontDoor["Azure Front Door Premium<br/>Optional managed HTTPS entry point"]
    privateLink["AFD-managed Private Link<br/>Optional origin isolation"]
    ingress["ACA-managed HTTPS ingress<br/>Public network access enabled or disabled"]

    subgraph vnet["Virtual network"]
      subgraph subnet["Delegated ACA infrastructure subnet"]
        environment["External ACA workload-profiles environment"]
        app["Container App<br/>React SPA + FastAPI API"]
        environment --> app
      end
      nat["NAT Gateway"]
    end

    egress["Static public egress IPv4"]
    identity["User-assigned managed identity"]
    acr["Azure Container Registry"]
    keyVault["Key Vault"]
    sql["Azure SQL"]
    azureAi["Azure OpenAI / Azure AI"]
    storage["Azure Storage"]
    logAnalytics["Log Analytics"]
    appInsights["Application Insights<br/>Optional OpenTelemetry"]
  end

  user -->|"HTTPS when Front Door enabled"| frontDoor
  frontDoor -.->|"Public HTTPS origin when Private Link is disabled"| ingress
  frontDoor -->|"Private origin when enabled"| privateLink
  privateLink --> ingress
  user -.->|"Direct ACA URL when public access is enabled"| ingress
  cli -->|"HTTPS when Front Door enabled"| frontDoor
  cli -.->|"Direct ACA URL when public access is enabled"| ingress
  ingress --> environment
  user -->|"MSAL PKCE sign-in"| entra
  cli -->|"Device-code sign-in"| entra
  entra -->|"Delegated Graph token"| user
  entra -->|"Delegated Graph token"| cli

  app -.->|"Uses"| identity
  identity -.->|"AcrPull"| acr
  identity -.->|"Key Vault reference<br/>(when configured)"| keyVault
  identity -.->|"Passwordless access"| sql
  identity -.->|"RBAC"| azureAi
  identity -.->|"Blob data access"| storage

  app -->|"Application egress"| nat
  environment -->|"Environment egress"| nat
  nat --> egress
  egress --> msGraph
  egress --> acr
  egress --> keyVault
  egress --> sql
  egress --> azureAi
  egress --> storage
  egress --> providers

  environment -->|"App logs"| logAnalytics
  app -.->|"Traces after agent setup"| appInsights
```

The base topology is public ACA-managed HTTPS ingress plus VNet-integrated fixed NAT egress. `enableFrontDoor=true` adds Front Door Premium as the preferred managed HTTPS URL. By default, the ACA origin remains concurrently public and can bypass Front Door. `enableFrontDoorPrivateLink=true` instead connects Premium Front Door to the ACA environment through Private Link; setting `disableContainerAppsPublicAccess=true` then removes the direct public ACA path. Bicep rejects public-access shutdown unless both Front Door and its Private Link origin are enabled. The team ADO infrastructure stage uses this isolated-origin mode; app-only runs preserve the existing access mode. Community examples leave all three Front Door settings disabled. Front Door mode requires `allowedCidr` to be empty because ACA sees Front Door rather than the original client. Front Door changes inbound routing only: outbound connections from ACA continue to use the NAT Gateway's static IPv4.

## Development Workflow

### Local development

```bash
cd frontend
npm install   # one-time: install frontend dependencies
npm start     # starts both backend (port 8000) and frontend (port 3000)
```

`npm start` runs `dev.py`, which launches the FastAPI backend and Vite dev server together, waits for the health check, and prints URLs when ready. Press Ctrl+C to stop both.

When `ENTRA_TENANT_ID`, `ENTRA_CLIENT_ID`, and `ENTRA_ALLOWED_GROUP_IDS` are all unset, auth is disabled and all requests are allowed. Setting only a subset is a startup configuration error. Swagger UI is available at `http://localhost:8000/docs`.

> ⚠️ Auth-disabled mode is for **local development only**. Never deploy to a network-accessible environment without all three authentication settings.

### Deployment workflows

```
Local dev → Build and push image → Preview Bicep changes → Deploy → Complete post-deployment steps
```

Community users can deploy `infrastructure.bicep` followed by `application.bicep` using the instructions below. For a fully provisioned isolated instance, use `deploy_instance.py` and [DEPLOY_NEW_INSTANCE.md](DEPLOY_NEW_INSTANCE.md). `gui-deploy.yml` is the Microsoft team's internal Azure DevOps workflow; it depends on team-owned ADO configuration and is not the community deployment interface.

`deploy_instance.py` uses the default `enableFrontDoor=false` path. Use direct Bicep when a community deployment needs Front Door. The script still automates resource creation, Entra setup, inline secrets, and selected RBAC, but its documented SQL and provider post-deployment steps remain required.

## Security

The existing public, compatibility-neutral `/api/health` endpoint includes readiness, runtime state, and the serving revision alongside its health fields. It remains HTTP 200 when runtime initialization fails; initialization exception details remain in access-controlled logs.

- **Authentication**: [MSAL](https://learn.microsoft.com/en-us/entra/msal/) [PKCE](https://oauth.net/2/pkce/) on the frontend (`@azure/msal-browser`) and public-client device-code authentication for the PyRIT CLI, backed by Microsoft Graph middleware on the backend. Both clients send delegated Graph tokens, and the backend authenticates them through Graph `/me`. These public-client flows require no client secrets or certificates.
- **Authorization**: Entra group checks use `allowedGroupObjectIds` for application access and `adminGroupObjectId` for backend configuration routes. Requires delegated Graph `User.Read`; the backend calls `/me/checkMemberGroups` and compares the returned transitive memberships with the configured group IDs. Each security group must also be assigned to the enterprise app (see Prerequisites §3). Authenticated deployments require at least one allowed group and fail to start without one. `/api/health` and `/api/auth/config` are intentional public exceptions, and `/api/media` accepts the expiring signed URLs the API returns for stored media; other `/api` routes require authentication when auth is enabled. Successful identity and membership results are cached in-process for 60 seconds, keyed by a SHA-256 token digest, to reduce Graph latency and throttling. Bearer tokens themselves are not stored in the cache.
- **Identity**: `deploy_instance.py` creates its user-assigned managed identity (UAMI) and grants AcrPull and Storage Blob Data Contributor before deploying Bicep. A direct Bicep deployment can create `<appName>-identity`, but the template creates no role assignments, so its first revision can remain unhealthy until required roles are granted and the revision is restarted. A healthy one-pass direct deployment uses an existing, pre-authorized UAMI. `AZURE_CLIENT_ID` is set to the UAMI's client ID so `DefaultAzureCredential` selects the correct identity.
- **Network**: `infrastructure.bicep` creates a VNet-integrated external Container Apps environment, one delegated ACA infrastructure subnet, a Standard NAT Gateway, and a static outbound IPv4. `privateEndpointSubnetAddressPrefix` adds a subnet for private endpoints, such as SQL. ACA supplies the generated HTTPS hostname and trusted certificate. In direct-ACA mode, `allowedCidr` optionally restricts public ingress to one IPv4 CIDR; an empty value permits public ingress. Front Door mode requires `allowedCidr` to be empty because ACA sees Front Door backend addresses, not the original client; Bicep and the team pipeline reject the invalid combination. Entra sign-in, enterprise-app assignment, and backend group checks remain mandatory application access controls.
- **Front Door**: `enableFrontDoor=true` creates a Premium profile, managed `azurefd.net` endpoint, HTTPS ACA origin, `/api/health` probe, uncached catch-all route, and 240-second origin response timeout matching the ACA HTTP ingress limit. `enableFrontDoorPrivateLink=true` targets the ACA managed environment with group ID `managedEnvironments`. The resulting private endpoint connection must be approved before AFD can route privately. `disableContainerAppsPublicAccess=true` disables the ACA environment public endpoint and CORS then permits only the AFD origin. The module does not create a WAF policy; application authentication and authorization remain mandatory.
- **Routing**: Inbound requests through Front Door do not traverse the NAT Gateway. When ACA public access remains enabled, users can also reach ACA directly. When Private Link is enabled and public access is disabled, all public application traffic enters through Front Door. Outbound connections from the ACA environment that leave the virtual network use the NAT Gateway's static public IPv4.
- **Response headers**: `SecurityHeadersMiddleware` adds [CSP](https://developer.mozilla.org/en-US/docs/Web/HTTP/CSP), HTTP Strict Transport Security (HSTS, production only), X-Frame-Options, X-Content-Type-Options, Referrer-Policy, Permissions-Policy, and Cache-Control (`no-store` on API routes). Swagger/OpenAPI disabled in production.
- **Data**: Azure SQL with managed identity authentication (no passwords)
- **Secrets**: When `envFileContents` is nonempty, Bicep stores it as an inline ACA secret. Otherwise, PyRIT reads and updates `envSecretName` directly through the app UAMI; that path requires `Key Vault Secrets Officer` and network access to the vault. `deploy_instance.py` uses the inline path.
- **Images**: Direct Bicep deployments must supply a unique tag or digest; the template does not reject `:latest`.
- **Supply chain**: [ACR](https://learn.microsoft.com/en-us/azure/container-registry/) pull uses managed identity RBAC. `deploy_instance.py` grants AcrPull, while direct Bicep callers manage it themselves. `frontend/.npmrc` pins the npm registry. `docker/Dockerfile` declares `ARG BASE_IMAGE` with no default — all callers pass it explicitly to avoid container supply chain security scanner warnings.
- **Tags**: Bicep applies the supplied `tags` object to every resource it creates; the default object includes Service/Owner/DataClass governance tags.
- **Logging**: Log Analytics (app logs) + optional [OTel](https://opentelemetry.io/) via Application Insights

## Prerequisites

> **Before you begin**: Run `az login` and confirm your subscription with `az account show`. You need permissions to create Entra app registrations, security groups, and Azure resource deployments.

The infrastructure and application Bicep templates create the Container Apps resources, dedicated network, NAT Gateway, static egress IP, and (unless supplied) Log Analytics workspace. Infrastructure can also declare an ACR and UAMI, but it does not push an image or create RBAC role assignments. The supported one-pass workflows therefore use an existing ACR and pre-authorized UAMI. Entra resources must be created separately through Microsoft Graph. The application template requires an existing Key Vault. See [Post-Deployment §2](#post-deployment) for direct-deployment RBAC.

Front Door is optional. When enabled, the subscription must have the `Microsoft.Cdn` resource provider registered. Private Link requires Front Door Premium and a workload-profiles ACA environment in a [supported Private Link region](https://learn.microsoft.com/azure/frontdoor/private-link#region-availability). The deployment principal also needs permission to read AFD origins and approve `Microsoft.App/managedEnvironments/privateEndpointConnections`. Azure requires ACA public network access to be disabled before private endpoints can be enabled, so converting an existing public origin has an unavoidable interval while the request is pending and AFD propagates the approval. The team workflow performs this cutover in the first infrastructure run on a slot that still has public access, and redeploys the prior public-origin configuration if post-cutover validation fails.

> **Migration boundary:** This template owns a dedicated VNet and creates a VNet-integrated workload-profiles environment. ACA environment network type is creation-time configuration. Do not apply this template in place to a legacy environment created without this VNet or with the former private-endpoint parameters. Deploy a parallel resource group/app/environment, validate it, and then migrate users and redirect URIs.

**Requirements:**

- [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) **2.84+** (version 2.77 has a known `content-already-consumed` bug)
- `jq` for the Bash redirect-URI set-union example
- Container image must be pushed to an existing ACR **before** deployment (see [§5 below](#5-container-image-must-be-pushed-to-acr-before-deployment))

**Quick reference** — what you need before running `az deployment group create`:

| # | What | How | Key Output |
| --- | --- | --- | --- |
| 1 | Resource group | `az group create` | `<rg>` name |
| 2 | Entra app registration | Portal or CLI (Graph API) | `entraClientId`, `entraTenantId` |
| 3 | User/admin groups + SP assignment | Portal or CLI | `allowedGroupObjectIds`, `adminGroupObjectId` |
| 4 | SQL server with Entra admin | Existing server | `sqlServerFqdn`, `sqlDatabaseName` |
| 5 | Container image in ACR | Docker build + push | `containerImage` |
| 6 | Key Vault | Existing vault | `keyVaultResourceId` |
| 7 | Pre-authorized UAMI | Existing identity | `existingManagedIdentityResourceId` |

### 1. Resource group

```bash
az group create --name <rg> --location <region>
```

### 2. Entra ID app registration (manual — not an ARM resource)

No secrets or certificates needed — MSAL PKCE uses only the client ID (public client).

```bash
# Create app registration (--service-management-reference may be required by your org)
APP_ID=$(az ad app create \
  --display-name pyrit-gui \
  --sign-in-audience AzureADMyOrg \
  --service-management-reference "<your-asset-id-or-ticket>" \
  --query appId -o tsv)
echo "entraClientId: $APP_ID"

# Create the service principal (enterprise app) used for group assignments
az ad sp create --id "$APP_ID" --output none

# Get the tenant ID (use this as entraTenantId)
az account show --query tenantId -o tsv
```

> **Fresh app registrations only**: The ACA and optional Front Door hostnames are known after deployment. For a newly created app with no existing SPA redirects, register the selected public URL and add the ACA URL only while ACA public access is enabled:
>
> ```bash
> ACA_FQDN=$(az deployment group show -g <rg> -n <application-deployment-name> \
>   --query properties.outputs.appFqdn.value -o tsv)
> FRONT_DOOR_FQDN=$(az deployment group show -g <rg> -n <infrastructure-deployment-name> \
>   --query properties.outputs.frontDoorFqdn.value -o tsv)
> PUBLIC_FQDN=${FRONT_DOOR_FQDN:-$ACA_FQDN}
> ACA_PUBLIC_ACCESS=$(az deployment group show -g <rg> -n <infrastructure-deployment-name> \
>   --query properties.outputs.containerAppsPublicNetworkAccess.value -o tsv)
> APP_OBJECT_ID=$(az ad app show --id "$APP_ID" --query id -o tsv)
> REDIRECT_URIS=$(jq -cn \
>   --arg aca "https://$ACA_FQDN" \
>   --arg public "https://$PUBLIC_FQDN" \
>   --arg publicAccess "$ACA_PUBLIC_ACCESS" \
>   '(if $publicAccess == "Disabled" then [$public] else [$aca, $public] end) | unique')
> PATCH_BODY=$(jq -cn --argjson uris "$REDIRECT_URIS" \
>   '{spa:{redirectUris:$uris}}')
> az rest --method PATCH \
>   --uri "https://graph.microsoft.com/v1.0/applications/$APP_OBJECT_ID" \
>   --headers 'Content-Type=application/json' \
>   --body "$PATCH_BODY"
> ```
>
> For replacement/migration deployments that reuse an app registration, do not run this command because it replaces the URI list. Use the set-union procedure in Post-Deployment instead.

**Configure delegated Microsoft Graph access and public-client login** (required):

In Azure Portal → App registrations → your app → **API permissions**:

1. Select **Add a permission** → **Microsoft Graph** → **Delegated permissions**.
2. Add `User.Read`.
3. Grant consent according to your tenant policy. `User.Read` does not normally require admin consent, but some tenants disable user consent.

The frontend requests `User.Read`. The backend treats the resulting Graph access token as opaque and forwards it only to fixed or allowlisted Graph endpoints. Graph validates the token when the backend calls `/me` and `/me/checkMemberGroups`.

Or via CLI (this adds `User.Read` without replacing other API permissions):

```bash
# Add delegated Microsoft Graph User.Read
# Graph app ID: 00000003-0000-0000-c000-000000000000
# User.Read delegated permission ID: e1fe6dd8-ba31-4d61-89e7-88639da4683d
az ad app permission add --id "$APP_ID" \
  --api 00000003-0000-0000-c000-000000000000 \
  --api-permissions e1fe6dd8-ba31-4d61-89e7-88639da4683d=Scope

# Enable device-code login without replacing existing API permissions
APP_OBJ_ID=$(az ad app show --id "$APP_ID" --query id -o tsv)
az rest --method PATCH \
  --url "https://graph.microsoft.com/v1.0/applications/$APP_OBJ_ID" \
  --body '{"isFallbackPublicClient":true}'
```

`isFallbackPublicClient` enables device-code login for `pyrit_scan` and `pyrit_shell`. In the Azure Portal, the equivalent setting is **Authentication → Advanced settings → Allow public client flows → Yes**.

### 3. Entra security groups (required for group-based authorization)

Create one or more security groups for authorized users and a group for configuration administrators. Multiple user groups can be specified as comma-separated IDs in `allowedGroupObjectIds`; set the admin group ID in `adminGroupObjectId`.

```bash
# Create security group for authorized users
# NOTE: This may require elevated permissions. If it fails, create the group
# in Azure Portal → Entra ID → Groups → New group (Security type).
GROUP_ID=$(az ad group create \
  --display-name "MyApp-Users" \
  --mail-nickname myapp-users \
  --query id -o tsv)
echo "allowedGroupObjectIds: $GROUP_ID"

# Create or retrieve the configuration administrator group
ADMIN_GROUP_ID=$(az ad group create \
  --display-name "MyApp-Admins" \
  --mail-nickname myapp-admins \
  --query id -o tsv)
echo "adminGroupObjectId: $ADMIN_GROUP_ID"

# Add users to the group
az ad group member add --group "MyApp-Users" --member-id <user-object-id>

# List current members
az ad group member list --group "MyApp-Users" --query '[].displayName' -o tsv
```

**IMPORTANT: Assign each group to the enterprise application.** This enables the recommended `appRoleAssignmentRequired` sign-in restriction in addition to the backend's Graph-based group authorization:

```bash
# Get the service principal (enterprise app) object ID
SP_ID=$(az ad sp show --id $APP_ID --query id -o tsv)

# Assign the security group (uses default access role)
az rest --method POST \
  --url "https://graph.microsoft.com/v1.0/servicePrincipals/$SP_ID/appRoleAssignedTo" \
  --body "{\"principalId\": \"$GROUP_ID\", \"resourceId\": \"$SP_ID\", \"appRoleId\": \"00000000-0000-0000-0000-000000000000\"}"

# Assign the configuration administrator group
az rest --method POST \
  --url "https://graph.microsoft.com/v1.0/servicePrincipals/$SP_ID/appRoleAssignedTo" \
  --body "{\"principalId\": \"$ADMIN_GROUP_ID\", \"resourceId\": \"$SP_ID\", \"appRoleId\": \"00000000-0000-0000-0000-000000000000\"}"

# Restrict token issuance to assigned users/groups only (recommended).
# Without this, any tenant user can obtain a token — they'll get a 403 from
# the backend group check, but defense-in-depth says reject at the IdP level.
az ad sp update --id $SP_ID --set appRoleAssignmentRequired=true
```

Enterprise-app assignment restricts sign-in through this SPA, but a Graph token is not client-bound at this backend. The configured allowed groups are therefore the backend's authoritative security boundary. Never deploy with an empty group list.

**Nested groups**: Entra enterprise app assignment does **not** cascade to nested groups. If group A contains group B as a member, only direct members of A are considered assigned. To grant access to members of B, assign B to the enterprise app separately and include both group IDs in `allowedGroupObjectIds`.

**App roles** (optional): You can define custom app roles on the app registration (e.g., `MyApp.User.All`) and assign groups to specific roles instead of the default access role. The backend authorizes using memberships returned by Graph, not token `groups` or `roles` claims, so app roles serve as organizational metadata and for `appRoleAssignmentRequired` gating at the IdP level.

### 4. Azure SQL server with Entra admin (existing)

The container app's managed identity authenticates via Entra — no SQL passwords.

```bash
# Check if Entra admin is already configured
az sql server ad-admin list \
  --resource-group <sql-rg> --server-name <sql-server>

# Set Entra admin (if not configured) — use your own user or a group
az sql server ad-admin create \
  --resource-group <sql-rg> \
  --server-name <sql-server> \
  --display-name "SQL Entra Admin" \
  --object-id <your-user-or-group-object-id>

# Get the SQL server FQDN (use this as sqlServerFqdn)
az sql server show \
  --resource-group <sql-rg> --name <sql-server> \
  --query fullyQualifiedDomainName -o tsv
```

### 5. Container image (**must be pushed to ACR before deployment**)

A shared ACR is used by both test and prod environments.

```bash
# Build image locally
cd <repo-root>
python docker/build_pyrit_docker.py --source local

# Tag with commit SHA (never use :latest)
COMMIT_SHA=$(git rev-parse --short HEAD)
ACR_NAME=<acr-name>

docker tag pyrit:latest $ACR_NAME.azurecr.io/pyrit:$COMMIT_SHA
az acr login --name $ACR_NAME
docker push $ACR_NAME.azurecr.io/pyrit:$COMMIT_SHA
echo "containerImage: $ACR_NAME.azurecr.io/pyrit:$COMMIT_SHA"
```

> `deploy_instance.py` and direct Bicep deployments both require the image to exist in ACR; neither path builds or pushes it.

### 6. Key Vault (existing)

`application.bicep` consumes an existing Key Vault reference; it never creates or deletes a vault. `deploy_instance.py` creates its vault before invoking Bicep. Secret behavior depends on the deployment path:

- `deploy_instance.py` passes `.env` content through `envFileContents`; Key Vault is a locked-down backup/audit copy and runtime does not read it.
- Direct Bicep deployments with empty `envFileContents` let PyRIT resolve and update `envSecretName` through the app UAMI. The identity needs `Key Vault Secrets Officer`, and the vault network policy must permit the Container Apps environment.

```bash
# Create a vault (if your org doesn't provide one)
az keyvault create \
  --resource-group <kv-rg> \
  --name <vault-name> \
  --enable-rbac-authorization true \
  --enable-purge-protection true

# Get the vault resource ID (use this as keyVaultResourceId)
az keyvault show --name <vault-name> --query id -o tsv
```

> **Note**: The vault should have `enableRbacAuthorization: true`. Diagnostic settings (AuditEvent logs) should be configured separately by the vault owner. `deploy_instance.py` creates its vault with `defaultAction=Deny` and only the deployer's IP allowlisted, then removes that rule and sets `publicNetworkAccess=Disabled` after writing the backup secret. The generic `az keyvault create` example above does not configure that network policy; apply your organization's approved policy and preserve a runtime path whenever using Key Vault references.

## Preview changes before deploying (recommended)

Use `what-if` to see what Azure will create, modify, or delete — without making any changes. Review the output before deploying.

```bash
az deployment group what-if \
  --name <infrastructure-deployment-name> \
  --resource-group <rg> \
  --template-file infra/infrastructure.bicep \
  --parameters @infra/parameters.infrastructure.json

az deployment group what-if \
  --name <application-deployment-name> \
  --resource-group <rg> \
  --template-file infra/application.bicep \
  --parameters @infra/parameters.application.json
```

The output shows a color-coded diff: green (+) for new resources, orange (~) for modifications, red (-) for deletions, and purple (\*) for no change.

## Deploy

For a healthy one-pass direct deployment, set `acrName` or `acrResourceId` to an existing registry and set `existingManagedIdentityResourceId` to a UAMI that already has AcrPull and all required data-plane permissions. If `envFileContents` is empty, that identity also needs `Key Vault Secrets Officer` and a network path to the vault. If Bicep creates the identity instead, expect to grant its roles after resource creation and restart the failed revision.

```bash
# Copy and fill in the phase-specific parameters
cp infra/parameters.infrastructure.example.json infra/parameters.infrastructure.json
cp infra/parameters.application.example.json infra/parameters.application.json

# Deploy infrastructure first, then the application
az deployment group create \
  --name <infrastructure-deployment-name> \
  --resource-group <rg> \
  --template-file infra/infrastructure.bicep \
  --mode Incremental \
  --parameters @infra/parameters.infrastructure.json

az deployment group create \
  --name <application-deployment-name> \
  --resource-group <rg> \
  --template-file infra/application.bicep \
  --mode Incremental \
  --parameters @infra/parameters.application.json
```

### Deployment outputs

Use deployment outputs rather than reconstructing public hostnames:

| Output | Meaning |
| --- | --- |
| `frontDoorFqdn` | Managed Front Door hostname; empty when disabled |
| `appFqdn` | Generated ACA hostname; inaccessible when ACA public access is disabled |
| `containerAppsPublicNetworkAccess` | Effective ACA environment public-access state |
| `frontDoorPrivateLinkRequestMessage` | Deterministic Private Link approval request message; empty when disabled |
| `egressPublicIpAddress` | Static outbound NAT IPv4 for provider allowlists |
| `natGatewayId`, `acaInfrastructureSubnetId`, `vnetName` | Created network resources |
| `managedIdentityPrincipalId`, `managedIdentityResourceId` | UAMI identifiers for RBAC and SQL setup |
| `acrLoginServer` | Effective existing/created registry hostname |
| `appInsightsConnectionString` | Application Insights value when OTel is enabled |

```bash
az deployment group show -g <rg> -n <infrastructure-deployment-name> --query properties.outputs
az deployment group show -g <rg> -n <application-deployment-name> --query properties.outputs
```

### Microsoft team Azure DevOps deployment

> This section documents the repository maintainers' internal pipeline. It depends on Microsoft team-owned ADO service connections, environments, and variable groups. It is not required or expected for community deployments; use direct Bicep or `deploy_instance.py` instead.

`gui-deploy.yml` is an **update-only** workflow for the pre-created test-v2 and prod-v2 stacks. `deployInfra`, `deployToTest`, and `deployToProd` all default to `true`:

| `deployInfra` | `deployToTest` | `deployToProd` | Workflow |
| --- | --- | --- | --- |
| `false` | `true` | `false` | Build, deploy app to test |
| `true` | `true` | `false` | Build, reconcile test infrastructure without changing the app, deploy app to test |
| `false` | `true` | `true` | Build, deploy app to test, production approval, deploy the same image to production |
| `true` | `true` | `true` | Build, test infrastructure, test app, production approval, production infrastructure, production app |
| `false` | `false` | `true` | Build, production approval, production app (test is skipped) |
| `true` | `false` | `true` | Build, production approval, production infrastructure, production app (test is skipped) |

A daily schedule at 15:00 UTC reconciles test infrastructure and deploys `main` to test, even when nothing changed, and then requests production approval to do the same for production with the same image; merges no longer deploy. Each run restarts test, and production once approved, so targets created in the GUI (Saved ones too, unless the deployment's `.pyrit_conf` sets `registry_recipes_source` to Blob storage), components added only to the live registry, and running scenarios are lost; `.env` edits in Key Vault and results in Azure SQL remain. To deploy sooner, queue a run by hand; clear `deployToProd` for a test-only run, or `deployInfra` for an app-only run. Production deployment requires `main` or a `releases/v*` branch; a run on another branch with `deployToProd=true` is rejected before the build. Approval rejects after 24 hours, so a run that nobody approves fails without changing production. Several runs can wait for approval at once: approve only the newest, because approving an older run after a newer one has deployed puts the older build back on production. The requester cannot self-approve. All stages remain in the run graph: infrastructure stages show **Skipped** when `deployInfra=false`, just as production stages do when production is disabled. App deployment accepts that intentional skip, but an infrastructure failure or cancellation blocks it.

Set `deployToTest=false` only with `deployToProd=true`, for example to deploy a release branch to production. The test database follows `main`, so a release branch that is older than `main` would fail its test schema check. Skipped test stages do not block production approval, but a failed or canceled test stage does. The approver must confirm the release was validated elsewhere.

The pipeline reads `gui-deploy.yml` and the deployment scripts from the queued commit. A release branch cut before this policy existed still enforces the `main`-only rule; cherry-pick the pipeline change into it before deploying it. Branch checks configured on the `copyrit-prod` ADO environment also apply and must allow `releases/v*`.

The Build job logs disk usage and prunes unused local Docker images and build cache before and after building, even on failure, to leave space for Component Governance scanning. Pushed ACR images are unaffected. This cleanup is only for disposable hosted agents, not shared self-hosted agents.

The application image installs the Python package versions in the checkout's `uv.lock`, and a stale lock fails the build. The build still downloads packages over the network, and the lock does not pin the base image.

#### Deployment structure

All four deployment stages reuse `infra/pipelines/deploy-stage.yml`, which keeps the variable groups, deployment job, checkout, and `AzureCLI@2` Bash task in one place. Each stage supplies its existing name, dependencies, runtime condition, slot, and phase:

| Phase | Script | Bicep template | Owns |
| --- | --- | --- | --- |
| Infrastructure | `infra/pipelines/deploy_infra.sh` | `infra/infrastructure.bicep` | Shared infrastructure and Private Link cutover/recovery |
| App | `infra/pipelines/deploy_app.sh` | `infra/application.bicep` | Container App image and configuration |
| App (before the app deployment) | `infra/pipelines/deploy_app.sh` | `infra/migration.bicep` | Database migration job |

The scripts share scope validation, preview, and readiness helpers in `deployment_common.sh`, but do not dispatch between phases or pass deployment-mode flags to Bicep. Only the app stage applies the Container App definition, once per environment.

#### Application deployment

**App-only is not image-only:** it reconciles the image and Bicep-defined application configuration, including environment variables, identity attachment, ingress, and scaling. It requires the same variable groups and existing topology as infrastructure-enabled deployment. Shared infrastructure resources are referenced rather than redeployed, and the app-only preview rejects writes outside the existing Container App. The existing ACA environment public/private access mode and Front Door resources are preserved.

The script verifies the exact requested image and its access mode: direct ACA `/api/health` when public access is enabled, or Front Door `/api/health` when public access is disabled. It never falls back from a failed private path to public access. A public-mode success is **not** certification of Private Link readiness. App-only liveness verification has a five-minute budget after ACA revision readiness.

The app stage then checks the readiness fields in `/api/health` through that same entry point, with a separate five-minute budget. This uncached endpoint preserves HTTP 200 and the existing `status`, `timestamp`, and `service` fields for backend availability checks, and adds `ready`, `state`, and the serving ACA `revision`. Deployment passes only on HTTP 200 with `ready: true` from the expected revision. The script waits for initialization, transient connection failures, or an older serving revision, but fails immediately if the expected revision reports `failed`, `restart-required`, or `stopping`, even though the endpoint remains HTTP 200. Invalid responses and timeouts fail deployment rather than being accepted as healthy. Infrastructure-only stages and Front Door probes continue to check backend availability without requiring runtime readiness.

On readiness failure, the pipeline prints the revision, the failure state or timeout reason, and a revision-specific `az containerapp logs show` command. Use that command or **Azure Portal > Container App > Monitoring > Log stream**, selecting the failed revision and console logs, to find `PyRIT startup failed` and its traceback. For historical startup errors, use **Monitoring > Logs** in the connected Log Analytics workspace. Exception details remain in access-controlled logs, not the public health response or pipeline output. `/api/health` and configuration recovery remain available when runtime initialization fails; repair the underlying source, permissions, or data, then restart the backend and retry deployment.

The internal app deployment checks the database and migrates it if needed before it applies the app (see [Database migration](#database-migration)). The new revision only checks the schema and fails readiness when the schema is not current. App-stage failures do not invoke infrastructure, image, or database rollback because migrations may make the previous image incompatible. The previous image digest is logged for an explicit recovery decision.

Direct community deployments use the same two templates as the internal pipeline: deploy `infrastructure.bicep` before `application.bicep`. Both phases use **Incremental** deployment mode so omitted resources are not deleted. The application phase requires existing infrastructure, a managed identity, and a registry.

#### Infrastructure deployment

`deployInfra` defaults to `true`, so every run reconciles shared infrastructure and networking; a slot that already matches the templates finishes this stage in a few minutes. Each infrastructure stage runs **before** the app deployment, leaving the existing Container App image and settings untouched. It supplies no image to Bicep and rejects previewed writes to the app or its child resources. Its health checks verify routing to the existing image and confirm that the app revision did not change. The following app stage then deploys the built digest and application configuration without further infrastructure reconciliation.

Front Door routes the GUI and its relative `/api` requests on the same origin. Infrastructure readiness checks therefore do not need to redeploy the app's CORS settings; those settings are reconciled in the app stage. Entra redirect URI registration remains an external prerequisite, and infrastructure health is not a browser sign-in check. Cross-origin clients need the app stage's updated CORS configuration before using a newly introduced origin.

`infra/pipelines/deploy_infra.sh` retains the existing infrastructure safeguards:

1. Build the source image and push a commit-SHA tag to ACR.
2. Capture the exact pushed digest for the app stages; infrastructure reads the current image only to verify that the running app remains healthy.
3. Require the existing app, environment, VNet, subnet, NAT, and reserved PIP; validate their IDs, prefixes, tags, SKU, allocation, and attachments.
4. Run a full ARM `what-if` through a fail-closed validator; reject malformed results, deletions, cross-resource-group writes, protected-network deltas other than the documented read-only NAT/PIP normalization, and core network, app, or Log Analytics workspace creates. The expected PIP protection lock may be created.
5. Reference the existing VNet and reserved PIP without redeploying them. Deploying the VNet would replace its subnet list and remove subnets that other deployments added, and some subscriptions' policy denies every public IP write, even an unchanged one. Deploy with Front Door Private Link, ACA public access disabled, and PIP protection enabled.
6. Validate the AFD origin targets the expected ACA environment, approve only active requests with the deterministic message, and require the ACA-side connection to report `Approved`. AFD can continue to display `Pending` after approval, so successful AFD health is the data-plane readiness signal.
7. Allow up to 60 minutes for Front Door propagation, then verify ACA public access is disabled, the unchanged app revision and Front Door `/api/health` are healthy, direct ACA access is unavailable, and the PIP resource ID/address is unchanged.
8. If the run started with ACA public access enabled and cutover validation fails, restore the public AFD origin and re-enable ACA public access without redeploying the app. A run that started with public access disabled fails without changing the access mode. Otherwise print the verified Front Door URL and static egress IPv4. App-stage failures do not trigger infrastructure rollback.

If the app isn't serving when the stage starts, for example because a failed migration left it stopped, step 7's health checks can't show whether infrastructure works, and failing them would stop the app stage from deploying a fix. The stage then skips the revision health and `/api/health` checks, but still verifies the access mode, the unchanged revision, and the egress IP. Serving means an active revision with a replica; a stopped revision still reports `Healthy`. On a slot that still has public access, the stage makes no changes instead, because it couldn't verify a switch to Private Link or tell when to roll it back. A later run with a serving app makes the switch.

`copyrit-gui-common` supplies the shared image settings:

| Variable                    | Purpose                                        |
| --------------------------- | ---------------------------------------------- |
| `acrName`, `acrLoginServer` | Existing shared registry name and login server |
| `imageName`                 | Repository name within the registry            |

Both `copyrit-gui-test` and `copyrit-gui-prod` supply:

| Variable | Purpose |
| --- | --- |
| `deploymentResourceGroup` | Pre-created dedicated resource group |
| `deploymentAppName` | Container App and resource-name prefix |
| `deploymentVnetAddressPrefix` | IPAM-approved, nonoverlapping VNet CIDR |
| `deploymentInfrastructureSubnetAddressPrefix` | Dedicated ACA subnet CIDR, `/27` minimum (`/26` recommended) |
| `deploymentAllowedClientCidr` | Must be empty (enforced). ACA sees Front Door backend addresses, not original client IPs |
| `managedIdentityResourceId` | Existing UAMI with ACR, Key Vault, SQL, and provider permissions |
| `entraTenantId`, `entraClientId` | SPA authentication configuration |
| `allowedGroupObjectIds` | Backend-authorized Entra security groups |
| `adminGroupObjectId` | Entra group authorized to manage backend configuration |
| `pyritConfigFileUri` | Optional credential-free Azure Blob URI for `.pyrit_conf` |
| `pyritConfigSeedUri` | Optional credential-free Azure Blob folder with a starting configuration for each deployed branch; see [Configuration](#configuration-pyrit_conf-and-env) |
| `sqlServerFqdn`, `sqlDatabaseName` | Existing SQL database |
| `keyVaultResourceId`, `envSecretName` | Existing runtime configuration secret |
| `acrResourceId`, `enableOtel` | Registry resource ID and observability setting |

The container image is not a library variable. The Build stage publishes the exact pushed digest as `immutableImage`, and both app stages consume that output. Infrastructure stages discover the existing image directly from ACA for health verification only. The stage template passes network-prefix variables only to infrastructure, and image, Entra, SQL, Key Vault, and application-config variables only to the app. Common scope, identity, registry, and observability inputs go to both. Clearing `deployInfra` still deploys app configuration changes, but not shared infrastructure changes. Do not add the legacy `image`, `resourceGroup`, `appName`, or `enablePrivateEndpoint` variables; the current workflow does not consume them.

Pipeline definition 139 reads `gui-deploy.yml` from the GitHub commit being queued. Treat YAML and variable-group contract changes as one release: do not remove old keys before the commit that consumes the replacement keys reaches the target branch. Otherwise ADO leaves unresolved `$(name)` text in Bash, where it is interpreted as command substitution. Likewise, define a new optional key such as `pyritConfigSeedUri`, even if empty, before deploying a commit that reads it; an undefined key stops the deployment.

`copyrit-gui-prod` must additionally define `prodApprovers` as the users or ADO groups allowed to approve `ManualValidation@1`. Protect the production variable group with ADO permissions; the approver list is authorization configuration, not a secret.

The resource group, registry, image-pull authorization, managed identity, Key Vault secret and access path, SQL user/roles and network path, and provider permissions must exist before the first pipeline run. The pipeline does not bootstrap those dependencies or update Entra redirect URIs. Setting `enableOtel=true` requires an infrastructure-enabled run to create Application Insights before app-only runs can reference it. The managed agent still requires the post-deployment command in Notes.

The internal workflow is update-only for networking: its app name and prefixes must resolve to the existing app/environment/VNet/subnet/NAT/PIP. It records the current PIP resource ID and address before preview, requires protected resources to remain unchanged except Azure read-only normalization, and verifies the same PIP/address after deployment.

The infrastructure stage also creates a `CanNotDelete` lock scoped to the reserved PIP. Its validated Front Door origin uses Private Link to the ACA environment, and the ACA public endpoint is disabled after a successful infrastructure deployment. App-only runs preserve that environment access mode, including an existing public-access fallback.

#### Database migration

Each internal app stage (test, and prod after approval) does these steps in sequence:

1. Validate the inputs and preview the app deployment. With `pyritConfigSeedUri`, reset the configuration folder from the deployed branch's seed (see [Configuration](#configuration-pyrit_conf-and-env)).
2. Preview, then create or update the manual ACA job `<deploymentAppName>-migrate` from `infra/migration.bicep`. This does not start the job. The job uses the built image, the app managed identity, and the app configuration sources. If job preparation fails, the running app is not stopped. Before updating the job, and again before starting each of its executions in steps 3, 4 and 6, the stage lists the job's executions. If any execution has not finished (its status is not `Succeeded`, `Failed`, `Stopped` or `Degraded`), for example a migration started by a canceled deployment, or if the list cannot be read, the stage aborts without deploying the app or stopping that execution; wait for it to finish, then run the stage again. Before step 5 the stage has not stopped the app, but a canceled deployment may already have stopped it; at step 6 the app stays offline. This check does not lock the job, so do not run two deployments of the same slot at once.
3. Start a check-only execution using the full deployed job template, changing only the migration container's arguments to `--check-only`, and wait up to about 10 minutes. This preserves its environment and resources. Every execution requires that the template's migration container still uses this deployment's image, so an update by another deployment cannot change the image that runs. It validates the database target and checks the schema without applying migrations. If it succeeds, skip steps 4–6: deploy without stopping the app, except as step 7 describes for a seeded deployment. If the execution fails, log the failure and continue to step 4. A template/start/status API error, interrupted execution, or polling timeout aborts deployment without stopping the app; a timed-out execution is stopped, and if the stop request fails, deployment reports an unknown execution state that must be confirmed before retrying.
4. Start a revision-check execution the same way with `--check-upgradable`, and wait up to about 10 minutes. It fails if the database is stamped with a revision that this image's migrations do not contain, which means a newer release already migrated it, or if the database is already at this image's head, so migrating cannot fix the schema mismatch (for example, a migration edited after it was deployed, a model change without a migration, or a manual database change). If it fails, abort deployment **without stopping the app**; deploy the newer release (or a later one), or investigate the schema mismatch.
5. Deactivate all active revisions and wait for their replicas, including replicas from inactive revisions, to stop. Each poll reads all revision states in one Azure API call. Missing or invalid replica counts do not count as zero. If shutdown is not confirmed, do not start the migration. The app is offline until step 7. This also supports a rerun when the app is already stopped.
6. Start the job the same way, with the migration container's check arguments removed, and wait up to the job's 2-hour `replicaTimeout`. Before opening a database connection, it verifies that the connection string identifies the deployment server and database. It then upgrades the schema and checks it. The job logs list each applied revision with timestamps and data-backfill progress. If the migration fails or times out, stop. The app stays offline and is not deployed. Fix the cause and run the stage again.
7. Deploy the app with `PYRIT_REQUIRE_CURRENT_SCHEMA=true`. The app checks the schema and does not migrate. If the app template did not change (for example, a rerun with the same image), the stage activates the previous revision again, including when a successful check skipped migration on an already-stopped app. With `pyritConfigSeedUri`, a revision that kept running is first stopped as in step 5, so it starts with the seeded configuration; the app is briefly offline.

Each deployment stage has a 3-hour timeout to fit the migration budget. Override poll counts with `PYRIT_SCHEMA_CHECK_POLL_ATTEMPTS` (default 30) and `PYRIT_MIGRATION_POLL_ATTEMPTS` (default 375), each `PYRIT_MIGRATION_POLL_SECONDS` (default 20) apart.

Azure SQL initialization checks the schema without migrating by default, including calls to `initialize_pyrit_async`. A migration requires the explicit migration command, or `skip_schema_migration=False` for non-production initialization. The internal backend's `PYRIT_REQUIRE_CURRENT_SCHEMA=true` also blocks that initialization opt-in and fails startup on a schema mismatch. The job can share the backend identity: SQL DDL permission alone does not trigger migrations. SQLite initialization is unchanged.

Because the app is offline during the migration, migrations do not need to be compatible with the previous image.

The job and backend use the same configuration loading rules: deployment-generated defaults, with `pyritConfigFileUri` as an optional override, then the configured environment sources. The job does not run initializers. `AZURE_SQL_DB_CONNECTION_STRING` must use a structured `mssql+pyodbc://` URL whose host and database match `sqlServerFqdn` and `sqlDatabaseName`. Opaque `odbc_connect`/DSN URLs and query parameters that override the target are rejected. A mismatch stops the migration before any database connection is opened.

**Manual step before you merge:** give the app managed identity DDL permission on each database. Run this as the SQL Entra administrator:

```sql
-- Test database (airtdev) and production database (airtprod)
ALTER ROLE db_ddladmin ADD MEMBER [<managed-identity-name>];
```

Without this permission, the first migration fails and the app stays stopped.

#### Private endpoint subnet

Private endpoints that the backends use, such as the SQL endpoint below, go in one subnet of the app VNet: `<deploymentAppName>-pe-subnet`. An administrator creates it once for each slot, in an unused range of the VNet such as a `/27`, and records the range with the network IPAM owner:

```bash
az network vnet subnet create -g <deploymentResourceGroup> --vnet-name <deploymentAppName>-vnet \
  --name <deploymentAppName>-pe-subnet --address-prefixes <unused-/27> \
  --default-outbound false --private-endpoint-network-policies Disabled
```

Infrastructure runs reference the existing VNet without deploying it, so they never create, change, or remove its subnets. Another deployment that adds a private endpoint here needs only `Microsoft.Network/virtualNetworks/subnets/join/action` on this subnet, plus `Microsoft.Network/virtualNetworks/join/action` on the VNet to link a private DNS zone. Don't give it write access to the VNet.

#### SQL isolation

The shared SQL servers allow public access from IP rules and Azure services. The target is: only the PyRIT backends (ACA app and migration job) reach SQL, through a private endpoint in the app VNet. The pipeline does not change SQL server access. It only shows a warning while public access is enabled.

**Manual steps (an administrator does these once for each slot):**

1. Create the [private endpoint subnet](#private-endpoint-subnet) if the slot doesn't have one.
2. Deploy the private endpoint and private DNS zone:

   ```bash
   az deployment group create -g <deploymentResourceGroup> \
     --template-file infra/sql_access.bicep \
     --parameters appName=<deploymentAppName> sqlServerResourceId=<sql-server-resource-id>
   ```

   Approve the private endpoint connection on the SQL server if it is pending.
3. Run an app deployment. Make sure that the migration job and `/api/health` succeed through the private endpoint.
4. Get approval from all owners of other clients of the shared server, or move PyRIT to a dedicated server. Disabling public access stops all public clients, including developer machines.
5. Disable public access, then deploy again to confirm the backends still work:

   ```bash
   az sql server update --ids <sql-server-resource-id> --enable-public-network false
   ```

6. Make sure that point-in-time restore is enabled. It is the database rollback path.

Network isolation does not replace SQL authorization. Keep SQL users limited to the backend identities and administrators.

#### Validation

Local tests cover stage wiring, parameter construction, input and what-if policies, and failure-handling helpers. Bicep tests compile the real phase templates and check resource ownership. They do not simulate ARM's deployment behavior. Validate service behavior with an Azure what-if and a test-environment run; a successful app-only run does not validate infrastructure cutover.

## Post-Deployment

1. **Configure browser and CLI public-client authentication** without removing existing migration/rollback URIs:

   ```bash
   ACA_FQDN=$(az deployment group show -g <rg> -n <application-deployment-name> \
     --query properties.outputs.appFqdn.value -o tsv)
   FRONT_DOOR_FQDN=$(az deployment group show -g <rg> -n <infrastructure-deployment-name> \
     --query properties.outputs.frontDoorFqdn.value -o tsv)
   PUBLIC_FQDN=${FRONT_DOOR_FQDN:-$ACA_FQDN}
   ACA_PUBLIC_ACCESS=$(az deployment group show -g <rg> -n <infrastructure-deployment-name> \
     --query properties.outputs.containerAppsPublicNetworkAccess.value -o tsv)
   APP_OBJECT_ID=$(az ad app show --id <entraClientId> --query id -o tsv)
   CURRENT_URIS=$(az rest --method GET \
     --uri "https://graph.microsoft.com/v1.0/applications/$APP_OBJECT_ID?\$select=spa" \
     --query 'spa.redirectUris' -o json)
   UPDATED_URIS=$(jq -cn \
     --argjson existing "$CURRENT_URIS" \
     --arg aca "https://$ACA_FQDN" \
     --arg public "https://$PUBLIC_FQDN" \
     --arg publicAccess "$ACA_PUBLIC_ACCESS" \
     '($existing // []) + (if $publicAccess == "Disabled" then [$public] else [$aca, $public] end) | unique')
   PATCH_BODY=$(jq -cn --argjson uris "$UPDATED_URIS" \
     '{spa:{redirectUris:$uris},isFallbackPublicClient:true}')
   az rest --method PATCH \
     --uri "https://graph.microsoft.com/v1.0/applications/$APP_OBJECT_ID" \
     --headers 'Content-Type=application/json' \
     --body "$PATCH_BODY"
   ```

    This requires an identity authorized to update the Entra application. It preserves existing redirect URIs and enables device-code login for `pyrit_scan` and `pyrit_shell`. Remove the old URI only after rollback is retired. For an existing deployment, run this post-deployment step directly; do not rerun `infra/deploy_instance.py`, whose resource creation steps are not idempotent.

2. **Grant managed identity RBAC** (required — the Bicep template does **not** create role assignments; the app will fail to start without AcrPull):

   ```bash
   MI_RESOURCE_ID=$(az containerapp show -g <rg> -n <appName> \
     --query 'keys(identity.userAssignedIdentities)[0]' -o tsv)
   MI_ID=$(az resource show --ids "$MI_RESOURCE_ID" --api-version 2023-01-31 \
     --query properties.principalId -o tsv)

   # Required — app won't start without AcrPull
   # To find acrResourceId: az acr show --name <acr-name> --query id -o tsv
   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "AcrPull" --scope <acrResourceId>

   # Required whenever envFileContents is empty so PyRIT can read and update
   # the configured Key Vault environment source.
   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "Key Vault Secrets Officer" \
     --scope <keyVaultResourceId>

   # Grant based on which services you use (scope as narrowly as possible)
   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "Cognitive Services OpenAI User" \
     --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.CognitiveServices/accounts/<aoai-name>

   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "Cognitive Services User" \
     --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.CognitiveServices/accounts/<content-safety-name>

   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "Storage Blob Data Contributor" \
     --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.Storage/storageAccounts/<storage-name>

   az role assignment create --assignee-object-id $MI_ID \
     --assignee-principal-type ServicePrincipal --role "Azure ML Data Scientist" \
     --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.MachineLearningServices/workspaces/<workspace-name>
   ```

3. **Create Azure SQL contained user** for the managed identity. Use the actual UAMI resource name; it is not necessarily `<appName>-identity` when an existing identity is supplied:

   ```sql
   -- Connect as Entra admin (Azure Portal Query Editor, Azure Data Studio, or sqlcmd)
   CREATE USER [<managed-identity-name>] FROM EXTERNAL PROVIDER;
   ALTER ROLE db_datareader ADD MEMBER [<managed-identity-name>];
   ALTER ROLE db_datawriter ADD MEMBER [<managed-identity-name>];
   ALTER ROLE db_ddladmin ADD MEMBER [<managed-identity-name>];
   ```

4. **Manage access** — Add or remove users via `allowedGroupObjectIds` and configuration administrators via `adminGroupObjectId`. Each group must also be assigned to the enterprise app.

## Access the GUI

```bash
ACA_FQDN=$(az deployment group show -g <rg> -n <application-deployment-name> \
  --query properties.outputs.appFqdn.value -o tsv)
FRONT_DOOR_FQDN=$(az deployment group show -g <rg> -n <infrastructure-deployment-name> \
  --query properties.outputs.frontDoorFqdn.value -o tsv)
PUBLIC_FQDN=${FRONT_DOOR_FQDN:-$ACA_FQDN}
echo "Public URL: https://$PUBLIC_FQDN"
```

Open the public URL and verify unauthenticated users are redirected to Entra and only assigned users in an allowed backend group can complete access. When `containerAppsPublicNetworkAccess` is `Disabled`, verify the generated ACA hostname is no longer publicly reachable.

## Configuration: .pyrit_conf and .env

The backend can load `.pyrit_conf` directly from Azure Blob Storage. Set `pyritConfigFileUri` to a credential-free blob HTTPS URI; the backend uses the Container App UAMI to read and update it. Leave it empty to generate configuration from `sqlServerFqdn` and `pyritInitializer`. Grant `Storage Blob Data Contributor` on the storage account or blob container. When using `deploy_instance.py`, pass that resource ID through `--pyrit-config-rbac-scope` so the helper grants access before starting the app.

To start every pipeline deployment from a known configuration, set `pyritConfigSeedUri` to a credential-free Blob folder with one subfolder per deployed branch, such as `<seed>/main/` and `<seed>/releases/v1.2.3/`. Before the database migration, the pipeline replaces the folder that holds `pyritConfigFileUri` with the deployed branch's subfolder, including any custom initializer scripts in it. Configuration edits saved in the GUI then last until the next deployment, which stops and starts an unchanged app revision so it loads the seed. Everything else in the configuration folder is deleted, so keep other stored data, such as scenario presets, suites, and saved recipes, outside it. If the branch has no subfolder with the configuration file, the deployment stops before changing the configuration or the app. Keep the configuration folder outside the whole seed folder, not just outside the deployed branch's subfolder, and point any `custom_initializers_source` in a seeded `.pyrit_conf` at the configuration folder. Because test and prod use different configuration folders, give each slot its own seed when a seeded `.pyrit_conf` sets `custom_initializers_source`; each stage reads the deployed branch's subfolder of its own slot's `pyritConfigSeedUri`. The pipeline's service connection needs `Storage Blob Data Reader` on the seed's container and `Storage Blob Data Contributor` on the configuration's container.

Write access to the configuration blob, to the seed, and to any `custom_initializers_source` the configuration names while `allow_custom_initializers` is enabled, lets a principal change code that the backend runs as its UAMI. Limit data-plane write roles on those scopes to the backend identity and principals trusted as configuration administrators.

### .pyrit_conf fields → Bicep params

| .pyrit_conf field | Bicep param | Env var | Notes |
| --- | --- | --- | --- |
| Complete file | `pyritConfigFileUri` | `PYRIT_CONFIG_FILE` | Optional Azure Blob URI loaded with managed identity |
| `initializers` | `pyritInitializer` | `PYRIT_INITIALIZER` | Default `target,technique`: populates the target and attack technique registries used by the GUI and scenarios |
| `operator` | — | Set per-user in the GUI |  |
| `operation` | — | Set per-user in the GUI |  |

### .env file → Container App secret

When `envFileContents` is provided, the template injects it as `PYRIT_ENV_CONTENTS`, and the container entrypoint writes it to `~/.pyrit/.env`. When it is empty, the entrypoint passes the versionless `envSecretName` URL to PyRIT as an editable Key Vault environment source.

To rotate the `.env` after deployment, the rotation path depends on which deploy path you used:

**For instances deployed via `infra/deploy_instance.py`:**

`updated.env` means a complete local configuration file in the same format as `infra/env.demo.template`; the filename is only a convention. Update the inline `env-file` secret through the Azure portal or an approved ARM deployment that reads `envFileContents` from a secure parameter file. The documented `az containerapp secret set --secrets` interface accepts literal `key=value` arguments; it has no documented `key=@file` form, and placing the `.env` value in that argument exposes it through process inspection.

Updating an application-scoped inline secret does not automatically update an existing revision. After changing the secret, restart the active revision:

```bash
APP_NAME=copyrit-{instance-name}
RESOURCE_GROUP=copyrit-{instance-name}
REVISION=$(az containerapp show -n "$APP_NAME" -g "$RESOURCE_GROUP" \
  --query properties.latestRevisionName -o tsv)
az containerapp revision restart -n "$APP_NAME" -g "$RESOURCE_GROUP" \
  --revision "$REVISION"
```

The `updated.env` file must include the auto-injected `AZURE_SQL_DB_CONNECTION_STRING` and `AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL` values from initial deploy (check the KV `env-global` backup or the deploy script's log output).

To keep the KV backup in sync, also run:

```bash
az keyvault secret set --vault-name copyrit-{instance-name}-kv \
  --name env-global --file ./updated.env
```

(Run this only from a host with an approved vault network path, or through a temporary network rule when policy permits.)

**For instances deployed via the Microsoft team `gui-deploy.yml` ADO workflow:**

Use the GUI configuration editor or another approved Key Vault secret-management path to update the secret named by `envSecretName`. Do not add plaintext `.env` content to an ADO variable group. Verify the app UAMI retains `Key Vault Secrets Officer` and that the vault network policy permits runtime access.

> ⚠️ **Anti-patterns to avoid:**
>
> - `az containerapp secret set --secrets "env-file=$ENV_CONTENT"` — passing the value as a literal CLI argument exposes it via `ps` while the command runs. Use the portal or secure ARM parameter-file path described above instead.
> - `az containerapp secret show --secret-name env-file` — returns the full plaintext to your terminal / shell history.
> - **Do not re-run `infra/deploy_instance.py` against an existing instance to rotate secrets.** The script's create steps (Entra app, SQL server, Key Vault, managed identity) are not idempotent and will either fail or produce duplicate Entra app registrations.

> ⚠️ `PYRIT_ENV_CONTENTS` may contain API keys. Ensure application logging does **not** dump environment variables or process state.

Supported Azure integrations, including OpenAI, Content Safety, and Speech, can use managed identity when their API-key settings are absent. Those paths use `DefaultAzureCredential`, which selects the container app UAMI through `AZURE_CLIENT_ID`; each service still requires its corresponding data-plane role. Non-Azure providers require their documented credentials in the `.env`.

## Notes

- **Network topology**: Public ACA-managed HTTPS ingress with optional `allowedCidr` plus VNet-integrated fixed NAT egress is the base topology. Front Door Premium is an optional inbound layer. Private Link plus disabled ACA public access makes Front Door the only public application path. The team ADO infrastructure stage enables this isolated-origin mode; app-only runs preserve shared networking and the environment access mode. `allowedCidr` must be empty when Front Door is enabled; Bicep rejects the combination.
- **Ingress vs. egress**: Front Door affects inbound requests only. The reserved NAT public IP remains the source for ACA-originated outbound connections.
- **NAT routing**: NAT Gateway supplies the outbound source IP only while the subnet's effective default route remains `Internet`. A UDR or propagated BGP `0.0.0.0/0` route to a firewall or gateway takes precedence; in that topology, allow-list the egress device's public IP instead.
- **Network outputs**: `egressPublicIpAddress`, `natGatewayId`, `acaInfrastructureSubnetId`, and `vnetName` describe the created network.
- **PIP lock**: `protectEgressPublicIp=true` creates a resource-scoped `CanNotDelete` lock. The internal ADO workflow enables it; community examples leave it disabled unless the operator explicitly opts in.
- **Existing egress IP**: `useExistingEgressPublicIp=true` references the `<appName>-egress-pip` created by an earlier deployment instead of redeploying it, for subscriptions whose policy denies every public IP write. The internal ADO workflow enables it.
- **Existing VNet**: `useExistingVnet=true` references the `<appName>-vnet` created by an earlier deployment instead of redeploying it. Deploying a VNet replaces its subnet list, which removes subnets added outside this template. The template's VNet and subnet settings then aren't applied. The internal ADO workflow enables it.
- **Log Analytics shared key**: `listKeys()` is the standard ACA pattern. The key is used during deployment only, not exposed to the application.
- **Workload profiles**: Consumption tier. Scenario FIFO admission is process-local, so deployments allow at most 1 active replica and default to 1 (no auto-scale). Supporting multiple replicas requires shared, database-backed admission or lease ownership before raising this limit.
- **Key Vault**: Bicep requires a supplied vault resource ID. The vault is backup/audit-only for `deploy_instance.py`, but it is the editable runtime source for deployments using `envSecretName`. Those app identities require `Key Vault Secrets Officer` and a permitted network path. AcrPull is still granted separately.
- **OpenTelemetry**: When `enableOtel=true`, configure the agent post-deploy:
  ```bash
  AI_CONN=$(az resource show -g <rg> -n <appName>-ai \
    --resource-type Microsoft.Insights/components --api-version 2020-02-02 \
    --query properties.ConnectionString -o tsv)
  az containerapp env telemetry app-insights set \
    --name <appName>-env -g <rg> --connection-string "$AI_CONN"
  ```
- **Existing resources**: Log Analytics, ACR, and a UAMI can be supplied to the infrastructure template; Key Vault must be supplied to the application template. Infrastructure creates its dedicated VNet, ACA subnet, NAT Gateway, and egress public IP; app-only deployment leaves these existing resources untouched. Although Bicep can declare an ACR when no registry is supplied, a separate bootstrap is required to push the image and authorize its identity before the app can run.
- **Azure CLI**: Version 2.84+ required (2.77 has a known bug).

## Teardown and Redeployment

```bash
az group delete --name <rg> --yes
```

Use resource-group deletion only for an unlocked, dedicated community deployment. Do not use it for Microsoft internal test/prod or a migration that shares identity, logging, DNS, or network resources with another app.

If `protectEgressPublicIp=true`, resource-group deletion is intentionally blocked. Before an approved egress migration, remove the IP from every downstream allowlist, record the replacement, and then remove the scoped lock explicitly:

```bash
PIP_ID=$(az network public-ip show -g <rg> -n <appName>-egress-pip \
  --query id -o tsv)
az lock list --resource "$PIP_ID" -o table
az lock delete --name <appName>-egress-pip-lock --resource "$PIP_ID"
```

Removing the lock does not delete the PIP; it only permits a separately approved delete or resource-group teardown.

Key Vault is external to Bicep ownership, but it can still reside in the deleted resource group. In particular, `deploy_instance.py` creates its purge-protected vault in the instance resource group. Deleting that group soft-deletes the vault and retains its name; recover the vault before redeploying the same instance name.

> **Note**: Entra ID resources (app registration, security groups) are **not** deleted by `az group delete`. Remove them manually if no longer needed.
