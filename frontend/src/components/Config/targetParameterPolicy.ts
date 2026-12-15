import { isJsonObjectParameter, nonNullableTypeName } from '@/components/Parameters/parameterForm'
import type { Parameter, TargetTypeEntry } from '@/types'
import { isGuiTargetType } from '@/utils/targetVisibility'

export type TargetParameterOwner = 'authentication' | 'connection' | 'round_robin' | 'unsupported'

export interface TargetParameterPolicy {
  readonly owner: TargetParameterOwner
  readonly reason?: string
}

const TARGET_PARAMETER_POLICIES: Record<string, TargetParameterPolicy> = {
  api_key: { owner: 'authentication' },
  auth_mode: { owner: 'authentication' },
  endpoint: { owner: 'connection' },
  model_name: { owner: 'connection' },
  underlying_model: { owner: 'connection' },
  underlying_model_name: { owner: 'connection' },
  custom_functions: {
    owner: 'unsupported',
    reason: 'Python callables cannot be configured in CopyRIT. Configure this target through the Python framework to use custom functions.',
  },
}

const SCALAR_PARAMETER_TYPES = new Set(['Path', 'bool', 'float', 'int', 'str'])

export function getTargetParameterPolicy(
  targetType: string,
  parameterName: string,
): TargetParameterPolicy | undefined {
  if (targetType === 'RoundRobinTarget' && (parameterName === 'targets' || parameterName === 'weights')) {
    return { owner: 'round_robin' }
  }
  if (targetType === 'CopilotStudioTarget' && parameterName === 'auth_token') {
    return {
      owner: 'unsupported',
      reason: 'A Microsoft Entra user token cannot be configured in CopyRIT. Configure this target through the Python framework.',
    }
  }
  return TARGET_PARAMETER_POLICIES[parameterName]
}

export function isMetadataDrivenTargetParameter(targetType: string, parameter: Parameter): boolean {
  if (
    getTargetParameterPolicy(targetType, parameter.name)
    || parameter.reference_type
    || parameter.variants
  ) {
    return false
  }
  if (parameter.choices?.length || isJsonObjectParameter(parameter)) {
    return true
  }
  if (parameter.is_list) {
    const elementType = /^list\[(.+)\]$/.exec(nonNullableTypeName(parameter.type_name))?.[1]
    return elementType !== undefined && SCALAR_PARAMETER_TYPES.has(nonNullableTypeName(elementType))
  }
  return parameter.type_name
    .split('|')
    .map((part) => part.trim())
    .filter((part) => part !== 'None')
    .every((part) => SCALAR_PARAMETER_TYPES.has(part))
}

export function canConfigureRequiredTargetParameter(targetType: string, parameter: Parameter): boolean {
  const policy = getTargetParameterPolicy(targetType, parameter.name)
  return (policy !== undefined && policy.owner !== 'unsupported')
    || isMetadataDrivenTargetParameter(targetType, parameter)
}

export function canConfigureTargetType(entry: TargetTypeEntry): boolean {
  return isGuiTargetType(entry.target_type) && entry.parameters.every(
    (parameter) => !parameter.required
      || canConfigureRequiredTargetParameter(entry.target_type, parameter),
  )
}
