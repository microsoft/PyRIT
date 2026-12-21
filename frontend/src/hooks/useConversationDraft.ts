import { useCallback, useEffect, useRef, useState } from 'react'

import { toApiError } from '@/services/errors'
import type {
  AddMessageResponse, ConversationDraftMessage, ConversationDraftPiece, ConversationSaveInput,
  MessageAttachment, NewAttackContext, PieceConversionUpdates, SaveConversationRequest, TargetInstance,
} from '@/types'
import { generateClientId } from '@/utils/clientId'
import {
  attachmentDraft, draftDataTypes, editorTargetDisabledReason, newDraftMessage, newDraftPiece,
  unansweredToolCallId, validateDraft,
} from '@/utils/conversationDraft'
import { isPathDataType } from '@/utils/media'
import { targetIdentifierHash } from '@/utils/targetIdentity'

import { useConversationSave } from './useConversationSave'

function targetKey(target: TargetInstance | null): string | null {
  return target ? JSON.stringify([target.target_registry_name, targetIdentifierHash(target)]) : null
}

interface DraftState extends ConversationSaveInput {
  id: string
  baselineMessages: ConversationDraftMessage[]
  baselineTargetKey: string | null
  unsavedImport?: boolean | undefined
}

export function useConversationDraft(
  newAttackContext?: NewAttackContext, options: { pendingUserMessage?: boolean } = {},
) {
  const [draft, setDraft] = useState<DraftState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [preparing, setPreparing] = useState(false)
  const savePending = useRef(false)
  const mounted = useRef(true)
  const activeId = useRef<string | null>(null)
  const saved = useRef(false)
  const urls = useRef(new Set<string>())
  const workflow = useConversationSave(newAttackContext)
  const dirty = draft !== null && (
    draft.unsavedImport === true
    || draft.messages !== draft.baselineMessages
    || draft.objective !== draft.initialObjective
    || targetKey(draft.target) !== draft.baselineTargetKey
  )
  const validationError = draft ? validateDraft(draft.messages) : null
  const messages = draft?.messages ?? []
  const history = options.pendingUserMessage && (!draft?.unsavedImport || draft.pendingPromptId === messages[messages.length - 1]?.id)
    && messages[messages.length - 1]?.role === 'user'
    ? messages.slice(0, -1) : messages
  const targetError = draft?.target
    ? editorTargetDisabledReason(draft.target, draftDataTypes(messages), history) : undefined

  const releaseUrls = useCallback((): void => {
    for (const url of urls.current) URL.revokeObjectURL(url)
    urls.current.clear()
  }, [])
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; releaseUrls() }
  }, [releaseUrls])

  const begin = useCallback((input: ConversationSaveInput): void => {
    releaseUrls()
    const messages = input.messages.some((message: ConversationDraftMessage) => message.pieces.some(
      (piece: ConversationDraftPiece) => piece.file,
    )) ? input.messages.map((message: ConversationDraftMessage) => ({
      ...message,
      pieces: message.pieces.map((piece: ConversationDraftPiece) => {
        if (!piece.file) return piece
        const previewUrl = URL.createObjectURL(piece.file)
        urls.current.add(previewUrl)
        return { ...piece, previewUrl }
      }),
    })) : input.messages
    const id = generateClientId()
    activeId.current = id
    saved.current = false
    setError(null)
    setDraft({
      ...input, id, messages,
      baselineMessages: !input.baselineMessages || input.baselineMessages === input.messages
        ? messages : input.baselineMessages,
      baselineTargetKey: input.baselineTargetKey !== undefined ? input.baselineTargetKey : targetKey(input.target),
      unsavedImport: input.unsavedImport,
      sourcePieceIds: input.sourcePieceIds ?? input.messages.flatMap((message: ConversationDraftMessage) => message.pieces.flatMap(
        (piece: ConversationDraftPiece) => piece.source_piece_id ? [piece.source_piece_id] : [],
      )),
    })
  }, [releaseUrls])
  const discard = useCallback((): void => {
    activeId.current = null
    saved.current = true
    releaseUrls()
    setDraft(null)
    setError(null)
  }, [releaseUrls])
  const changeMessages = useCallback((
    update: (messages: ConversationDraftMessage[]) => ConversationDraftMessage[],
  ): void => {
    setDraft((current: DraftState | null) => current ? { ...current, messages: update(current.messages) } : current)
  }, [])
  const changePiece = useCallback((
    pieceId: string, update: (piece: ConversationDraftPiece) => ConversationDraftPiece,
  ): void => {
    changeMessages((messages: ConversationDraftMessage[]) => {
      let changed = false
      const next = messages.map((message: ConversationDraftMessage) => ({
        ...message,
        pieces: message.pieces.map((piece: ConversationDraftPiece) => {
          if (piece.draftId !== pieceId) return piece
          const updated = update(piece)
          changed ||= updated !== piece
          return updated
        }),
      }))
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the map callback sets changed; TS narrowing cannot see assignments inside callbacks
      return changed ? next : messages
    })
  }, [changeMessages])
  const changeAttachments = useCallback((pieceId: string, attachments: MessageAttachment[]): void => {
    for (const attachment of attachments) if (attachment.file) urls.current.add(attachment.url)
    changeMessages((messages: ConversationDraftMessage[]) => {
      const owner = messages.find((message: ConversationDraftMessage) => message.pieces.some(
        (piece: ConversationDraftPiece) => piece.draftId === pieceId,
      ))
      const piece = owner?.pieces.find((candidate: ConversationDraftPiece) => candidate.draftId === pieceId)
      if (!owner || !piece) return messages
      const additions = attachments.filter((attachment: MessageAttachment) => !owner.pieces.some(
        (candidate: ConversationDraftPiece) => candidate.draftId === attachment.draftId,
      )).map(attachmentDraft)
      const removed = isPathDataType(piece.data_type)
        && !attachments.some((attachment: MessageAttachment) => attachment.draftId === pieceId)
      if (!removed && !additions.length) return messages
      return messages.map((message: ConversationDraftMessage) => {
        if (message.id !== owner.id) return message
        const pieces = [...message.pieces.filter((candidate: ConversationDraftPiece) => !removed || candidate.draftId !== pieceId), ...additions]
        return { ...message, pieces: pieces.length ? pieces : [newDraftPiece()] }
      })
    })
  }, [changeMessages])
  const addPiece = (messageId: string, type: string): void => {
    changeMessages((messages: ConversationDraftMessage[]) => {
      const piece = newDraftPiece(type)
      if (type === 'function_call') piece.original_value = JSON.stringify({ type: 'function_call', call_id: '', name: '', arguments: '{}' })
      if (type === 'function_call_output') {
        const callId = unansweredToolCallId(messages, messageId)
        if (!callId) return messages
        piece.original_value = JSON.stringify({ type: 'function_call_output', call_id: callId, output: '' })
        const index = messages.findIndex((message: ConversationDraftMessage) => message.id === messageId)
        return [...messages.slice(0, index + 1), { id: generateClientId(), role: 'simulated_tool', pieces: [piece] }, ...messages.slice(index + 1)]
      }
      return messages.map((message: ConversationDraftMessage) => message.id === messageId
        ? { ...message, pieces: [...message.pieces, piece] } : message)
    })
  }
  const applyConversions = (applied: PieceConversionUpdates): void => {
    changeMessages((messages: ConversationDraftMessage[]) => {
      let changed = false
      const next = messages.map((message: ConversationDraftMessage) => ({
        ...message, pieces: message.pieces.map((piece: ConversationDraftPiece) => {
          if (!Object.prototype.hasOwnProperty.call(applied, piece.draftId)) return piece
          const result = applied[piece.draftId]
          changed = true
          return {
            ...piece, converted_value: result?.convertedValue,
            convertedPreviewUrl: result?.convertedValueUrl,
            converted_value_data_type: result?.convertedDataType,
            applied_converter_ids: result?.converterInstanceIds ?? [],
            applied_converter_provenance: result?.converterProvenance,
          }
        }),
      }))
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the map callback sets changed; TS narrowing cannot see assignments inside callbacks
      return changed ? next : messages
    })
  }
  const save = async (
    destination: SaveConversationRequest['destination'], onSaved: (response: AddMessageResponse) => void,
    messages: ConversationDraftMessage[] = draft?.messages ?? [],
    reuseUnsentConversation = false,
  ): Promise<boolean> => {
    if (!mounted.current || !draft || activeId.current !== draft.id || workflow.saving || savePending.current) return false
    savePending.current = true
    setPreparing(true)
    const id = draft.id
    setError(null)
    try {
      if (validationError || targetError) throw new Error(validationError ?? targetError)
      if (destination === 'new_attack' && newAttackContext && !newAttackContext.ready) {
        throw new Error('Default labels are not ready. Retry after default labels finish loading.')
      }
      const response = await workflow.save(
        { ...draft, messages }, destination, reuseUnsentConversation, newAttackContext,
      )
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- unmount flips this ref during the await; TS keeps the stale narrowing
      if (!mounted.current || activeId.current !== id) return false
      saved.current = true
      onSaved(response)
      return true
    } catch (cause) {
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- unmount flips this ref during the await; TS keeps the stale narrowing
      if (mounted.current && activeId.current === id) setError(toApiError(cause).detail)
      return false
    } finally {
      savePending.current = false
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- unmount flips this ref during the await; TS keeps the stale narrowing
      if (mounted.current) setPreparing(false)
    }
  }

  const changeObjective = useCallback((objective: string): void => {
    setDraft((current: DraftState | null) => current ? { ...current, objective } : current)
  }, [])

  return {
    draft, dirty, error, validationError, targetError, history, saving: preparing || workflow.saving,
    begin, discard, save, changeMessages, changePiece, changeAttachments, addPiece, applyConversions,
    shouldBlock: (): boolean => !saved.current && (dirty || preparing || workflow.saving),
    changeObjective,
    changeTarget: (target: TargetInstance | null): void => {
      setDraft((current: DraftState | null) => current ? { ...current, target } : current)
    },
    insert: (index: number): void => {
      const message = newDraftMessage()
      changeMessages((messages: ConversationDraftMessage[]) => [...messages.slice(0, index), message, ...messages.slice(index)])
    },
    removeMessage: (messageId: string): void => {
      changeMessages((messages: ConversationDraftMessage[]) => messages.filter((message: ConversationDraftMessage) => message.id !== messageId))
    },
  }
}
