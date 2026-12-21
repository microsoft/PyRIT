import type {
  ConverterConfigurationRequest, ConverterInputPiece, ConverterPipelineStage,
  MessageAttachment, MessagePieceRequest, PieceConversion,
} from '@/types'
import { generateClientId } from '@/utils/clientId'
import { fileMimeType } from '@/utils/fileTypes'
import { getPromptText, mimeTypeToDataType } from '@/utils/messageMapper'

export const PIECE_TYPE_TO_DATA_TYPE: Record<string, string> = {
  text: 'text',
  image: 'image_path',
  audio: 'audio_path',
  video: 'video_path',
  file: 'binary_path',
}

export type { PieceConversion } from '@/types'

export {
  basenameFromValue,
  buildMediaUrl,
  dataTypeToAttachmentKind,
  isPathDataType,
} from '@/utils/media'

export function withDraftIdentity(attachment: MessageAttachment): MessageAttachment {
  return { ...attachment, draftId: attachment.draftId ?? generateClientId() }
}

export function attachmentsFromFiles(files: File[]): MessageAttachment[] {
  return files.map((file: File): MessageAttachment => {
    const type = file.type.startsWith('image/') ? 'image' : file.type.startsWith('audio/') ? 'audio'
      : file.type.startsWith('video/') ? 'video' : 'file'
    const mimeType = type === 'file' ? fileMimeType(file) : file.type
    return withDraftIdentity({ type, name: file.name, url: URL.createObjectURL(file), mimeType, size: file.size, file })
  })
}

export function buildConverterInputs(text: string, attachments: MessageAttachment[]): ConverterInputPiece[] {
  return [
    { id: 'text', pieceType: 'text', name: 'Text', dataType: 'text', value: getPromptText(text, attachments) },
    ...attachments.map((attachment: MessageAttachment): ConverterInputPiece => {
      if (!attachment.draftId) throw new Error('Draft attachment is missing its identity.')
      return {
        id: attachment.draftId,
        pieceType: attachment.type,
        name: attachment.name,
        dataType: attachment.sourceDataType ?? mimeTypeToDataType(attachment.mimeType),
        value: attachment.sourceValue ?? attachment.url,
        // A stored reference is sent as `value`; `url` is its display URL (signed for blob storage).
        ...(attachment.sourceValue != null ? { displayUrl: attachment.url } : {}),
        file: attachment.file,
      }
    }),
  ]
}

export function hasConverterValue(input: ConverterInputPiece, value: string): boolean {
  return input.dataType === 'text' ? value.length > 0 : value.trim().length > 0
}

/** Match request piece ordering, retaining empty original text when it has an applied result. */
export function buildDraftPieceIds(
  text: string,
  attachments: MessageAttachment[],
  conversions: Record<string, PieceConversion> = {},
): string[] {
  return buildConverterInputs(text, attachments)
    .filter((input: ConverterInputPiece) => input.id !== 'text' || input.value.length > 0 || conversions.text !== undefined)
    .map((input: ConverterInputPiece) => input.id)
}

/** Attach applied results by draft identity without changing each piece's original value. */
export function applyConvertedValues(
  pieces: MessagePieceRequest[],
  pieceIds: string[],
  conversions: Record<string, PieceConversion>,
): MessagePieceRequest[] {
  if (Object.keys(conversions).length === 0) return pieces
  if (pieces.length !== pieceIds.length) throw new Error('Message pieces do not match the draft identities.')
  return pieces.map((piece: MessagePieceRequest, index: number): MessagePieceRequest => {
    const pieceId = pieceIds[index]
    const conversion = pieceId !== undefined ? conversions[pieceId] : undefined
    return conversion ? {
      ...piece,
      converted_value: conversion.convertedValue,
      converted_value_data_type: conversion.convertedDataType,
      applied_converter_ids: conversion.converterInstanceIds,
      ...(conversion.converterProvenance ? { applied_converter_provenance: conversion.converterProvenance } : {}),
    } : piece
  })
}

/** Build unapplied pipelines for independent repeats, skipping exact applied previews. */
export function buildRequestConverterConfigurations(
  inputs: ConverterInputPiece[],
  pieceIds: string[],
  pipelines: Record<string, ConverterPipelineStage[]>,
  conversions: Record<string, PieceConversion>,
): ConverterConfigurationRequest[] {
  return pieceIds.flatMap((pieceId: string, index: number): ConverterConfigurationRequest[] => {
    if (conversions[pieceId]) return []
    const input = inputs.find((candidate: ConverterInputPiece) => candidate.id === pieceId)
    if (!input) throw new Error('Message piece has no matching converter input.')
    const stages = pipelines[input.pieceType] ?? []
    if (stages.some((stage: ConverterPipelineStage) => stage.temporary)) {
      throw new Error('Apply temporary converter settings with Add converted value before repeating a message.')
    }
    return stages.length ? [{
      converter_ids: stages.map((stage: ConverterPipelineStage) => stage.converterId),
      indexes_to_apply: [index],
    }] : []
  })
}
