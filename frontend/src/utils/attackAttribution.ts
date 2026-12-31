/** Labels as an attack request takes them: the operator is a field of its own. */
export function splitOperatorLabel(
  labels: Readonly<Record<string, string>> | undefined,
): { operator?: string; labels: Record<string, string> } {
  const { operator, ...rest } = labels ?? {}
  return { ...(operator ? { operator } : {}), labels: rest }
}
