import type {
  BackendMessage, ChatConverterSnapshot, ConversationDraftMessage, ConversationDraftPiece, ConversationDraftRole,
  ConverterInputPiece, MessageAttachment, PieceConversion, SaveConversationRequest, TargetInstance,
} from '@/types'
import { generateClientId } from './clientId'
import { dataTypeToAttachmentType, mimeTypeToDataType, uploadedFileValue } from './messageMapper'
import { buildMediaUrl, isPathDataType } from './media'
import { withoutGenerationInfo } from './requestGeneration'

export const DRAFT_ROLES: ConversationDraftRole[] = ['system', 'user', 'simulated_assistant', 'simulated_tool', 'developer']
export const NEW_MESSAGE_ROLES: ConversationDraftRole[] = ['system', 'developer', 'user', 'simulated_assistant']

export function draftDataTypes(messages: ConversationDraftMessage[]): string[] {
  return [...new Set(messages.flatMap((message: ConversationDraftMessage) => message.pieces
    .map((piece: ConversationDraftPiece) => piece.converted_value_data_type ?? piece.data_type)))]
}

export function historyReplayDisabledReason(
  target: TargetInstance, history?: ReadonlyArray<{ readonly role: string }>,
): string | undefined {
  if (history?.length === 0) return undefined
  const capabilities = target.capabilities
  const systemSetup = history !== undefined && capabilities?.supports_multi_turn && capabilities.supports_system_prompt
    && history.every((message: { readonly role: string }) => message.role === 'system' || message.role === 'developer')
  const supportsReplay = target.supports_history_replay
    ?? Boolean(capabilities?.supports_editable_history && capabilities.supports_multi_turn)
  if (!systemSetup && !supportsReplay) {
    return 'This target does not support editable history.'
  }
  return undefined
}

export function editorTargetDisabledReason(
  target: TargetInstance, dataTypes: string[], history?: ReadonlyArray<{ readonly role: string }>,
): string | undefined {
  const replayError = historyReplayDisabledReason(target, history)
  if (replayError) return replayError
  const unsupported = dataTypes.filter((type: string) => !target.capabilities?.supported_input_modalities.includes(type))
  if (unsupported.length) return `This target does not support these history data types: ${unsupported.join(', ')}.`
  return undefined
}

export function canBranchFirstPrompt(
  target: TargetInstance, messages: ReadonlyArray<{ readonly role: string }>, index: number,
): boolean {
  const history = messages.slice(0, index)
  return messages[index]?.role === 'user'
    && history.every((message: { readonly role: string }) => message.role === 'system' || message.role === 'developer')
    && !historyReplayDisabledReason(target, history)
    && (target.capabilities?.supports_multi_turn === false
      || Boolean(historyReplayDisabledReason(target, messages.slice(0, index + 1))))
}

export function unansweredToolCallId(messages: ConversationDraftMessage[], messageId: string): string | undefined {
  const responses = new Set<string>()
  const calls: string[] = []
  for (const message of messages) {
    for (const piece of message.pieces) {
      const type = piece.converted_value_data_type ?? piece.data_type
      if (!['function_call', 'function_call_output'].includes(type)) continue
      let value: unknown
      try { value = JSON.parse(piece.converted_value ?? piece.original_value) }
      catch { continue } // Incomplete payloads remain visible with validateDraft's error.
      if (!value || typeof value !== 'object' || Array.isArray(value)) continue
      const data = value as Record<string, unknown>
      const id = data.call_id ?? data.id
      if (typeof id !== 'string' || !id.trim()) continue
      if (type === 'function_call_output') responses.add(id)
      else if (message.id === messageId) calls.push(id)
    }
  }
  return calls.find((id: string) => !responses.has(id))
}

export function newDraftPiece(dataType = 'text'): ConversationDraftPiece {
  return { draftId: generateClientId(), data_type: dataType, original_value: '' }
}

export function newDraftMessage(): ConversationDraftMessage {
  return { id: generateClientId(), role: 'user', pieces: [newDraftPiece()] }
}

export function validateDraft(messages: ConversationDraftMessage[]): string | null {
  const calls = new Set<string>()
  const responses = new Set<string>()
  for (const [index, message] of messages.entries()) {
    if (!message.pieces.length) return `Message ${index + 1} needs content. Add a piece or delete the message.`
    for (const piece of message.pieces) {
      const type = piece.converted_value_data_type ?? piece.data_type
      if (!['function_call', 'function_call_output', 'tool_call'].includes(type)) continue
      const prefix = `Message ${index + 1}: `
      try {
        const value: unknown = JSON.parse(piece.converted_value ?? piece.original_value)
        if (!value || typeof value !== 'object' || Array.isArray(value)) return `${prefix}Tool content must be a JSON object.`
        const data = value as Record<string, unknown>
        if (type === 'function_call_output') {
          if (message.role !== 'simulated_tool') return `${prefix}A tool response needs the simulated_tool role.`
          if (typeof data.call_id !== 'string' || !calls.has(data.call_id) || responses.has(data.call_id)) {
            return `${prefix}A tool response needs one preceding, unanswered call with the same call ID.`
          }
          if (!('output' in data)) return `${prefix}A tool response needs an output.`
          responses.add(data.call_id)
        } else {
          if (message.role !== 'simulated_assistant') return `${prefix}A tool call needs the simulated_assistant role.`
          if (type === 'tool_call') continue
          const id = data.call_id ?? data.id
          const functionData = data.function && typeof data.function === 'object'
            ? data.function as Record<string, unknown> : data
          if (typeof id !== 'string' || !id.trim() || typeof functionData.name !== 'string'
            || !functionData.name.trim() || typeof functionData.arguments !== 'string') {
            return `${prefix}A tool call needs a call ID, a name, and JSON arguments.`
          }
          const args: unknown = JSON.parse(functionData.arguments)
          if (!args || typeof args !== 'object' || Array.isArray(args)) return `${prefix}Arguments must be a JSON object.`
          if (calls.has(id)) return `${prefix}Duplicate tool call ID: ${id}`
          calls.add(id)
        }
      } catch {
        return `${prefix}Tool content and arguments must be valid JSON.`
      }
    }
  }
  return null
}

export function toConversationDraft(messages: BackendMessage[]): ConversationDraftMessage[] {
  return messages.map((message: BackendMessage): ConversationDraftMessage => {
    const role = message.role === 'assistant' ? 'simulated_assistant'
      : message.role === 'tool' ? 'simulated_tool' : message.role
    if (!DRAFT_ROLES.some((candidate: string) => candidate === role)) {
      throw new Error(`Cannot edit unsupported role: ${role}`)
    }
    return {
      id: generateClientId(),
      role: role as ConversationDraftRole,
      pieces: message.message_pieces.map((piece): ConversationDraftPiece => ({
        draftId: generateClientId(),
        source_piece_id: piece.id,
        data_type: piece.original_value_data_type,
        original_value: piece.original_value ?? '',
        converted_value: piece.converted_value,
        converted_value_data_type: piece.converted_value_data_type,
        mime_type: piece.original_value_mime_type ?? undefined,
        prompt_metadata: withoutGenerationInfo(piece.prompt_metadata),
        previewUrl: piece.original_value_url ?? undefined,
        convertedPreviewUrl: piece.converted_value_url ?? undefined,
        filename: piece.original_filename ?? undefined,
      })),
    }
  })
}

export function draftAttachment(piece: ConversationDraftPiece): MessageAttachment {
  return {
    draftId: piece.draftId,
    type: dataTypeToAttachmentType(piece.data_type),
    name: piece.filename ?? piece.data_type,
    url: piece.previewUrl ?? buildMediaUrl(piece.original_value),
    mimeType: piece.mime_type ?? 'application/octet-stream',
    file: piece.file,
    sourceValue: piece.file ? undefined : piece.original_value,
    sourceDataType: piece.data_type,
    pieceId: piece.source_piece_id,
    metadata: piece.prompt_metadata,
  }
}

export function draftMessageToInput(message: ConversationDraftMessage): {
  text: string; attachments: MessageAttachment[]; textMetadata?: Record<string, unknown> | undefined
} {
  const pieces: ConversationDraftPiece[] = message.pieces.map((piece: ConversationDraftPiece): ConversationDraftPiece => piece.converted_value === undefined ? piece : {
    ...piece,
    original_value: piece.converted_value,
    data_type: piece.converted_value_data_type ?? piece.data_type,
    source_piece_id: piece.converted_value === piece.original_value
      && (piece.converted_value_data_type ?? piece.data_type) === piece.data_type ? piece.source_piece_id : undefined,
    file: undefined,
    // The converted value becomes the original, so its display URL (signed for blob storage) does too.
    previewUrl: piece.convertedPreviewUrl,
  })
  const textPieces = pieces.filter((piece: ConversationDraftPiece) => !isPathDataType(piece.data_type))
  const textMetadata = textPieces.reduce<Record<string, unknown>>(
    (metadata: Record<string, unknown>, piece: ConversationDraftPiece) => ({ ...metadata, ...piece.prompt_metadata }), {},
  )
  return {
    text: textPieces.map((piece: ConversationDraftPiece) => piece.original_value).join('\n'),
    textMetadata: Object.keys(textMetadata).length ? textMetadata : undefined,
    attachments: pieces.filter((piece: ConversationDraftPiece) => isPathDataType(piece.data_type)).map(draftAttachment),
  }
}

export function draftMessageToComposer(
  message: ConversationDraftMessage, snapshot: ChatConverterSnapshot,
): ReturnType<typeof draftMessageToInput> & { converters: ChatConverterSnapshot; notice?: string } {
  const textPieces = message.pieces.filter((piece: ConversationDraftPiece) => !isPathDataType(piece.data_type))
  if (textPieces.length > 1) {
    if (textPieces.every((piece: ConversationDraftPiece) => piece.data_type === 'text'
      && (piece.converted_value_data_type ?? piece.data_type) === 'text')) {
      const combined: ConversationDraftPiece = {
        draftId: generateClientId(), data_type: 'text',
        original_value: textPieces.map((piece: ConversationDraftPiece) => piece.original_value).join('\n'),
        converted_value: textPieces.some((piece: ConversationDraftPiece) => piece.converted_value !== undefined)
          ? textPieces.map((piece: ConversationDraftPiece) => piece.converted_value ?? piece.original_value).join('\n')
          : undefined,
        converted_value_data_type: 'text',
        prompt_metadata: textPieces.reduce<Record<string, unknown>>(
          (acc, piece: ConversationDraftPiece) => (piece.prompt_metadata ? { ...acc, ...piece.prompt_metadata } : acc),
          {},
        ),
      }
      const prompt = draftMessageToComposer({
        ...message, pieces: [combined, ...message.pieces.filter((piece: ConversationDraftPiece) => isPathDataType(piece.data_type))],
      }, snapshot)
      if (prompt.converters.applied.text) prompt.converters.applied.text.manuallyEdited = true
      return {
        ...prompt,
        notice: 'Multiple text pieces were combined. Original and converted text are retained; their separate text-stage edits cannot be combined.',
      }
    }
    return {
      ...draftMessageToInput(message),
      converters: { ...snapshot, workingInputs: {}, stageResults: {}, errors: {}, applied: {} },
      notice: 'Multiple text pieces were combined into one prompt. Their separate original/converted values and stage edits cannot be shown in one text input.',
    }
  }
  const text = textPieces[0]?.original_value ?? ''
  const attachments = message.pieces.filter((piece: ConversationDraftPiece) => isPathDataType(piece.data_type))
    .map(draftAttachment)
  const textMetadata = textPieces[0]?.prompt_metadata
  const workingInputs: ChatConverterSnapshot['workingInputs'] = {}
  const stageResults: ChatConverterSnapshot['stageResults'] = {}
  const errors: ChatConverterSnapshot['errors'] = {}
  const applied: ChatConverterSnapshot['applied'] = {}
  for (const piece of message.pieces) {
    const id = piece === textPieces[0] ? 'text' : piece.draftId
    const workingInput = snapshot.workingInputs[piece.draftId]
    if (workingInput !== undefined) workingInputs[id] = workingInput
    const stageResult = snapshot.stageResults[piece.draftId]
    if (stageResult !== undefined) stageResults[id] = stageResult
    const err = snapshot.errors[piece.draftId]
    if (err !== undefined) errors[id] = err
    const previous = snapshot.applied[piece.draftId]
    const convertedType = piece.converted_value_data_type ?? piece.data_type
    if (piece.converted_value !== undefined && (piece.converted_value !== piece.original_value
      || convertedType !== piece.data_type || piece.applied_converter_ids?.length || previous)) {
      const conversion: PieceConversion = {
        pieceId: id,
        pieceType: isPathDataType(piece.data_type) ? dataTypeToAttachmentType(piece.data_type) : 'text',
        originalValue: piece.original_value,
        convertedValue: piece.converted_value,
        ...(piece.convertedPreviewUrl ? { convertedValueUrl: piece.convertedPreviewUrl }
          : previous?.convertedValueUrl && previous.convertedValue === piece.converted_value
            && previous.convertedDataType === convertedType ? { convertedValueUrl: previous.convertedValueUrl } : {}),
        convertedDataType: convertedType,
        converterInstanceIds: piece.applied_converter_ids ?? previous?.converterInstanceIds ?? [],
        converterProvenance: piece.applied_converter_provenance ?? previous?.converterProvenance,
        ...(previous?.manuallyEdited || (previous && previous.convertedValue !== piece.converted_value)
          ? { manuallyEdited: true } : {}),
      }
      applied[id] = conversion
    }
  }
  return {
    text,
    attachments,
    ...(textMetadata !== undefined ? { textMetadata } : {}),
    converters: { ...snapshot, workingInputs, stageResults, errors, applied },
  }
}

export function attachmentDraft(attachment: MessageAttachment): ConversationDraftPiece {
  return {
    draftId: attachment.draftId ?? generateClientId(),
    data_type: attachment.sourceDataType ?? mimeTypeToDataType(attachment.mimeType),
    original_value: attachment.sourceValue ?? '',
    mime_type: attachment.mimeType,
    previewUrl: attachment.url,
    filename: attachment.name,
    file: attachment.file,
    prompt_metadata: attachment.metadata,
  }
}

export function draftConverterInputs(messages: ConversationDraftMessage[], selected: Set<string>): ConverterInputPiece[] {
  return messages.flatMap((message: ConversationDraftMessage, index: number) => selected.has(message.id)
    ? message.pieces.filter((piece: ConversationDraftPiece) => piece.data_type === 'text' || isPathDataType(piece.data_type))
      .map((piece: ConversationDraftPiece): ConverterInputPiece => ({
        id: piece.draftId,
        name: `Message ${index + 1}: ${piece.filename ?? piece.data_type}`,
        pieceType: piece.data_type === 'text' ? 'text' : dataTypeToAttachmentType(piece.data_type),
        dataType: piece.data_type,
        value: piece.original_value,
        ...(piece.previewUrl ? { displayUrl: piece.previewUrl } : {}),
        file: piece.file,
      }))
    : [])
}

export async function serializeDraft(messages: ConversationDraftMessage[]): Promise<SaveConversationRequest['messages']> {
  return Promise.all(messages.map(async (message: ConversationDraftMessage) => ({
    role: message.role,
    pieces: await Promise.all(message.pieces.map(async (piece: ConversationDraftPiece) => ({
      data_type: piece.data_type,
      original_value: piece.file ? await uploadedFileValue(piece.file) : piece.original_value,
      converted_value: piece.converted_value,
      converted_value_data_type: piece.converted_value_data_type,
      applied_converter_ids: piece.converted_value === undefined ? undefined : piece.applied_converter_ids,
      applied_converter_provenance: piece.converted_value === undefined ? undefined : piece.applied_converter_provenance,
      source_piece_id: piece.source_piece_id,
      mime_type: piece.mime_type,
      prompt_metadata: withoutGenerationInfo(piece.prompt_metadata),
    }))),
  })))
}
