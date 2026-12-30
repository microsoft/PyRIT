import {
  fileToBase64,
  mimeTypeToDataType,
  dataTypeToAttachmentType,
  buildDataUri,
  backendMessageToFrontend,
  backendMessageToOriginalDraft,
  backendMessagesToFrontend,
  mergeBackendMessages,
  attachmentToMessagePieceRequest,
  buildMessagePieces,
  startAttachmentUpload,
  uploadedFileValue,
} from "./messageMapper";
import type { BackendMessage, BackendMessagePiece, BackendScore, MessageAttachment } from "../types";
import { mediaApi } from "@/services/api";
import { waitFor } from "@testing-library/react";
import type { MediaUploadResponse } from "../types";

jest.mock("@/services/api", () => ({
  mediaApi: { upload: jest.fn() },
}));

describe("messageMapper", () => {
  describe("staged attachment uploads", () => {
    beforeEach(() => {
      jest.clearAllMocks();
    });

    it("should refresh from the server expiry with a one-hour buffer rather than a fixed lease", async () => {
      const file = new File(["image"], "server-expiry.png", { type: "image/png" });
      const now = Date.now();
      jest.mocked(mediaApi.upload)
        .mockResolvedValueOnce({ value: "pyrit-upload:first", expires_at: (now + 2 * 60 * 60 * 1000) / 1000 })
        .mockResolvedValueOnce({ value: "pyrit-upload:renewed", expires_at: (now + 4 * 60 * 60 * 1000) / 1000 });
      const clock = jest.spyOn(Date, "now").mockReturnValue(now);
      try {
        const first = startAttachmentUpload(file);
        await first;
        clock.mockReturnValue(now + 60 * 60 * 1000 - 1);
        expect(startAttachmentUpload(file)).toBe(first);
        clock.mockReturnValue(now + 60 * 60 * 1000);
        expect(await startAttachmentUpload(file)).toEqual({ status: "uploaded", value: "pyrit-upload:renewed" });
        expect(mediaApi.upload).toHaveBeenCalledTimes(2);
      } finally {
        clock.mockRestore();
      }
    });

    it("should bound file reads and uploads together and release capacity after a failure", async () => {
      const completions: Array<{ resolve: (value: MediaUploadResponse) => void; reject: (error: Error) => void }> = [];
      jest.mocked(mediaApi.upload).mockImplementation(() => new Promise((resolve, reject) => {
        completions.push({ resolve, reject });
      }));
      const reads = jest.spyOn(FileReader.prototype, "readAsDataURL");
      try {
        const files = Array.from({ length: 5 }, (_, index) => new File([String(index)], `${index}.png`, { type: "image/png" }));
        const uploads = files.map((file) => startAttachmentUpload(file));
        expect(startAttachmentUpload(files[4])).toBe(uploads[4]);
        await waitFor(() => expect(completions).toHaveLength(3));
        expect(reads).toHaveBeenCalledTimes(3);
        completions[0].reject(new Error("Upload unavailable"));
        await waitFor(() => expect(completions).toHaveLength(4));
        expect(reads).toHaveBeenCalledTimes(4);
        completions[1].resolve({ value: "second" });
        await waitFor(() => expect(completions).toHaveLength(5));
        completions.slice(2).forEach(({ resolve }, index) => resolve({ value: `remaining-${index}` }));
        const results = await Promise.all(uploads);
        expect(results[0]).toEqual({ status: "failed", detail: "Upload unavailable" });
        expect(results.slice(1).every((result) => result.status === "uploaded")).toBe(true);
      } finally {
        completions.forEach(({ resolve }) => resolve({ value: "cleanup" }));
        reads.mockRestore();
      }
    });

    it("should expose invalid server expiration as an upload failure", async () => {
      jest.mocked(mediaApi.upload).mockResolvedValueOnce({ value: "invalid", expires_at: Number.NaN });
      expect(await startAttachmentUpload(new File(["image"], "invalid.png"))).toEqual({
        status: "failed", detail: "The upload returned an invalid staging expiration.",
      });
    });

    it("should upload distinct File objects independently and reuse each stored value across draft copies", async () => {
      const first = new File(["first"], "same.png", { type: "image/png" });
      const second = new File(["second"], "same.png", { type: "image/png" });
      jest.mocked(mediaApi.upload)
        .mockResolvedValueOnce({ value: "/stored/first.png" })
        .mockResolvedValueOnce({ value: "/stored/second.png" });
      const pending = startAttachmentUpload(first);
      expect(startAttachmentUpload(first)).toBe(pending);
      await Promise.all([pending, startAttachmentUpload(second)]);
      const attachment: MessageAttachment = {
        type: "image", name: first.name, url: "blob:local", file: first, mimeType: first.type,
        metadata: { retained: true }, pieceId: "original-piece",
      };
      expect(await attachmentToMessagePieceRequest({ ...attachment })).toMatchObject({
        original_value: "/stored/first.png", original_prompt_id: "original-piece",
        mime_type: first.type, prompt_metadata: { retained: true },
      });
      expect(await attachmentToMessagePieceRequest({ ...attachment, file: second })).toMatchObject({
        original_value: "/stored/second.png",
      });
      expect(mediaApi.upload).toHaveBeenCalledTimes(2);
    });

    it("should not silently resend bytes after a background upload fails", async () => {
      const file = new File(["image"], "failure.png", { type: "image/png" });
      jest.mocked(mediaApi.upload).mockRejectedValueOnce(new Error("Storage unavailable"));
      expect(await startAttachmentUpload(file)).toEqual({ status: "failed", detail: "Storage unavailable" });
      await expect(attachmentToMessagePieceRequest({
        type: "image", name: file.name, url: "blob:local", mimeType: file.type, file,
      })).rejects.toThrow("Upload failed for failure.png: Storage unavailable");
      expect(mediaApi.upload).toHaveBeenCalledTimes(1);
    });

    it("should upload only the failed file again when a caller retries", async () => {
      const good = new File(["image"], "good.png", { type: "image/png" });
      const bad = new File(["image"], "bad.png", { type: "image/png" });
      jest.mocked(mediaApi.upload)
        .mockResolvedValueOnce({ value: "pyrit-upload:good" })
        .mockRejectedValueOnce(new Error("Storage unavailable"))
        .mockResolvedValueOnce({ value: "pyrit-upload:bad" });
      await startAttachmentUpload(good);
      await startAttachmentUpload(bad);

      expect(await uploadedFileValue(good, true)).toBe("pyrit-upload:good");
      expect(await uploadedFileValue(bad, true)).toBe("pyrit-upload:bad");
      expect(mediaApi.upload).toHaveBeenCalledTimes(3);
    });

    it("should refresh an expired staging lease from the retained draft File before sending", async () => {
      const file = new File(["image"], "old.png", { type: "image/png" });
      jest.mocked(mediaApi.upload)
        .mockResolvedValueOnce({ value: "pyrit-upload:old" })
        .mockResolvedValueOnce({ value: "pyrit-upload:fresh" });
      await startAttachmentUpload(file);
      const later = jest.spyOn(Date, "now").mockReturnValue(Date.now() + 24 * 60 * 60 * 1000);
      try {
        expect(await attachmentToMessagePieceRequest({
          type: "image", name: file.name, url: "blob:local", mimeType: file.type, file,
        })).toMatchObject({ original_value: "pyrit-upload:fresh" });
        expect(mediaApi.upload).toHaveBeenCalledTimes(2);
      } finally {
        later.mockRestore();
      }
    });
  });

  describe("mergeBackendMessages", () => {
    const timestamp = "2026-01-01T00:00:00Z";
    const piece = (id: string, overrides: Partial<BackendMessagePiece> = {}): BackendMessagePiece => ({
      id, timestamp, original_value_data_type: "text", original_value: `original ${id}`,
      converted_value_data_type: "text", converted_value: `converted ${id}`, scores: [], response_error: "none",
      ...overrides,
    });
    const turn = (sequence: number, pieces: BackendMessagePiece[], role: string = "assistant"): BackendMessage => ({
      turn_number: sequence, role, created_at: timestamp, message_pieces: pieces,
    });
    const score = (id: string, pieceId: string): BackendScore => ({
      id, message_piece_id: pieceId, scorer_type: "StoredScorer", score_type: "true_false",
      score_value: "true", timestamp,
    });

    it("should merge split multimodal pieces with their original values, scores and media provenance", () => {
      const text = piece("a", { scores: [score("text-score", "a")] });
      const image = piece("b", {
        original_value_data_type: "image_path", original_value: "/original.png",
        original_value_url: "/api/media?path=original.png", original_filename: "original.png",
        converted_value_data_type: "image_path", converted_value: "/converted.png",
        converted_value_url: "/api/media?path=converted.png", converted_filename: "converted.png",
        prompt_metadata: { video_id: "stored-video" }, converter_identifiers: [{ hash: "converter" }],
        scores: [score("image-score", "b")],
      });
      const audio = piece("c", {
        converted_value_data_type: "audio_path", converted_value: "/recording.wav",
        converted_value_url: "/api/media?path=recording.wav",
      });
      const first = [turn(-1, [piece("context")], "system"), turn(0, [text], "user")];
      const merged = mergeBackendMessages(first, [turn(0, [image, audio], "user"), turn(1, [piece("reply")])]);

      expect(merged.map((message) => [message.turn_number, message.role])).toEqual([[-1, "system"], [0, "user"], [1, "assistant"]]);
      expect(merged[1].message_pieces).toEqual([text, image, audio]);
      expect(first[1].message_pieces).toEqual([text]);
      const displayed = backendMessagesToFrontend(merged, [0])[1];
      expect(displayed).toMatchObject({ sequence: 0, isPartial: true, content: "converted a", originalContent: "original a\noriginal c" });
      expect(displayed.displayPieces?.map((entry) => entry.pieceId)).toEqual(["a", "b", "c"]);
      expect(displayed.displayPieces?.[1].scores?.[0]).toMatchObject({ id: "image-score", message_piece_id: "b", pieceIndex: 1 });
      expect(displayed.attachments?.[0]).toMatchObject({
        pieceId: "b", url: "/api/media?path=converted.png", sourceValue: "/converted.png", metadata: { video_id: "stored-video" },
      });
      expect(displayed.originalAttachments?.[0]).toMatchObject({ pieceId: "b", url: "/api/media?path=original.png" });
    });

    it("should deduplicate overlapping piece and score IDs through multiple boundaries", () => {
      const original = piece("a", { scores: [score("one", "a")] });
      const updated = { ...original, scores: [score("one", "a"), score("two", "a")] };
      let merged = mergeBackendMessages([], [turn(-1, [original])]);
      merged = mergeBackendMessages(merged, [turn(-1, [updated, piece("b")])]);
      merged = mergeBackendMessages(merged, [turn(-1, [piece("b"), piece("c")]), turn(0, [piece("d")], "simulated_assistant")]);
      expect(merged).toHaveLength(2);
      expect(merged[0].message_pieces.map((entry) => entry.id)).toEqual(["a", "b", "c"]);
      expect(merged[0].message_pieces[0].scores.map((entry) => entry.id)).toEqual(["one", "two"]);
      expect(backendMessagesToFrontend(merged, []).every((message) => message.isPartial === false)).toBe(true);
      expect(backendMessagesToFrontend(merged)[0]).not.toHaveProperty("isPartial");
    });

    it("should order saved turns and pieces by sequence, timestamp and ID", () => {
      const earlier = piece("z", { timestamp: "2025-12-31T23:59:00Z" });
      const merged = mergeBackendMessages([turn(9, [piece("b")])], [
        turn(9, [piece("a"), earlier]), turn(-2, [piece("context")], "developer"),
      ]);
      expect(merged.map((message) => message.turn_number)).toEqual([-2, 9]);
      expect(merged[1].message_pieces.map((entry) => entry.id)).toEqual(["z", "a", "b"]);
      expect(merged[1].created_at).toBe(earlier.timestamp);
    });

    it("should retain supplied piece order for legacy payloads without timestamps", () => {
      const merged = mergeBackendMessages([], [turn(0, [piece("z", { timestamp: undefined }), piece("a", { timestamp: undefined })])]);
      expect(merged[0].message_pieces.map((entry) => entry.id)).toEqual(["z", "a"]);
      expect(mergeBackendMessages([], [])).toEqual([]);
    });

    it.each(["", "Z", "+00:00"])("should preserve Python microsecond ordering across saved pages with timezone %s", (zone: string) => {
      const earlier = piece("ffffffff-ffff-ffff-ffff-ffffffffffff", { timestamp: `2026-11-01T10:00:00.123100${zone}` });
      const later = piece("00000000-0000-0000-0000-000000000000", { timestamp: `2026-11-01T10:00:00.123900${zone}` });
      const merged = mergeBackendMessages([turn(0, [earlier])], [turn(0, [later, earlier])]);
      expect(merged[0].message_pieces.map((entry) => entry.id)).toEqual([earlier.id, later.id]);
      expect(merged[0].created_at).toBe(earlier.timestamp);
      expect(backendMessagesToFrontend(merged, [])[0].displayPieces?.map((entry) => entry.pieceId)).toEqual([earlier.id, later.id]);
    });

    it("should use IDs only after timezone and fractional precision represent the same instant", () => {
      const last = piece("ffffffff-ffff-ffff-ffff-ffffffffffff", { timestamp: "2026-11-01T11:00:00.123100+01:00" });
      const first = piece("00000000-0000-0000-0000-000000000000", { timestamp: "2026-11-01T10:00:00.1231Z" });
      const merged = mergeBackendMessages([], [turn(0, [last, first])]);
      expect(merged[0].message_pieces.map((entry) => entry.id)).toEqual([first.id, last.id]);
    });

    it("should reject changed turn roles or piece ownership rather than combine inconsistent evidence", () => {
      const saved = turn(0, [piece("a")], "user");
      expect(() => mergeBackendMessages([saved], [turn(0, [piece("b")])])).toThrow(/changed role/);
      expect(() => mergeBackendMessages([saved], [turn(1, [piece("a")], "user")])).toThrow(/changed turns/);
    });
  });

  describe("fileToBase64", () => {
    it("should convert a file to base64 string", async () => {
      const file = new File(["hello world"], "test.txt", {
        type: "text/plain",
      });
      const result = await fileToBase64(file);
      // base64 of "hello world"
      expect(result).toBe("aGVsbG8gd29ybGQ=");
    });

    it("should convert an image file to base64", async () => {
      const content = new Uint8Array([137, 80, 78, 71]); // PNG magic bytes
      const file = new File([content], "test.png", { type: "image/png" });
      const result = await fileToBase64(file);
      expect(typeof result).toBe("string");
      expect(result.length).toBeGreaterThan(0);
    });

    it("should handle empty file", async () => {
      const file = new File([""], "empty.txt", { type: "text/plain" });
      const result = await fileToBase64(file);
      expect(result).toBe("");
    });
  });

  describe("mimeTypeToDataType", () => {
    it("should map image MIME types to image_path", () => {
      expect(mimeTypeToDataType("image/png")).toBe("image_path");
      expect(mimeTypeToDataType("image/jpeg")).toBe("image_path");
      expect(mimeTypeToDataType("image/gif")).toBe("image_path");
    });

    it("should map audio MIME types to audio_path", () => {
      expect(mimeTypeToDataType("audio/wav")).toBe("audio_path");
      expect(mimeTypeToDataType("audio/mpeg")).toBe("audio_path");
      expect(mimeTypeToDataType("audio/ogg")).toBe("audio_path");
    });

    it("should map video MIME types to video_path", () => {
      expect(mimeTypeToDataType("video/mp4")).toBe("video_path");
      expect(mimeTypeToDataType("video/webm")).toBe("video_path");
    });

    it("should map other MIME types to binary_path", () => {
      expect(mimeTypeToDataType("application/pdf")).toBe("binary_path");
      expect(mimeTypeToDataType("text/plain")).toBe("binary_path");
    });
  });

  describe("dataTypeToAttachmentType", () => {
    it("should map image data types to image", () => {
      expect(dataTypeToAttachmentType("image_path")).toBe("image");
      expect(dataTypeToAttachmentType("image")).toBe("image");
    });

    it("should map audio data types to audio", () => {
      expect(dataTypeToAttachmentType("audio_path")).toBe("audio");
      expect(dataTypeToAttachmentType("audio")).toBe("audio");
    });

    it("should map video data types to video", () => {
      expect(dataTypeToAttachmentType("video_path")).toBe("video");
      expect(dataTypeToAttachmentType("video")).toBe("video");
    });

    it("should map other data types to file", () => {
      expect(dataTypeToAttachmentType("text")).toBe("file");
      expect(dataTypeToAttachmentType("binary_path")).toBe("file");
    });
  });

  describe("buildDataUri", () => {
    it("should build a data URI from base64 and MIME type", () => {
      const result = buildDataUri("aGVsbG8=", "image/png");
      expect(result).toBe("data:image/png;base64,aGVsbG8=");
    });

    it("should build audio data URI", () => {
      const result = buildDataUri("YXVkaW8=", "audio/wav");
      expect(result).toBe("data:audio/wav;base64,YXVkaW8=");
    });
  });

  describe("backendMessageToOriginalDraft", () => {
    it("restores only original text and media without converted output", () => {
      const msg: BackendMessage = {
        turn_number: 2,
        role: "user",
        message_pieces: [
          {
            id: "text-to-pdf",
            original_value_data_type: "text",
            converted_value_data_type: "binary_path",
            original_value: "original persisted prompt",
            converted_value: "/converted/report.pdf",
            converted_value_mime_type: "application/pdf",
            converted_filename: "converted.pdf",
            scores: [],
            response_error: "none",
          },
          {
            id: "image-to-text",
            original_value_data_type: "image_path",
            converted_value_data_type: "text",
            original_value: "/original/evidence.png",
            original_value_url: "/api/media?path=%2Foriginal%2Fevidence.png",
            original_value_mime_type: "image/png",
            original_filename: "evidence.png",
            converted_value: "converted image description",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-01-01T00:00:00Z",
      };

      const result = backendMessageToOriginalDraft(msg);

      expect(result.content).toBe("original persisted prompt");
      expect(result.attachments).toEqual([
        expect.objectContaining({
          name: "evidence.png",
          url: "/api/media?path=%2Foriginal%2Fevidence.png",
          sourceValue: "/original/evidence.png",
          sourceDataType: "image_path",
        }),
      ]);
      expect(result.attachments).not.toEqual(
        expect.arrayContaining([
          expect.objectContaining({ name: "converted.pdf" }),
        ])
      );
    });

    it("preserves a persisted attachment data type when rebuilding it for resubmission", async () => {
      const msg: BackendMessage = {
        turn_number: 2,
        role: "user",
        message_pieces: [
          {
            id: "binary-image",
            original_value_data_type: "binary_path",
            converted_value_data_type: "binary_path",
            original_value: "/original/evidence.png",
            original_value_url: "/api/media?path=%2Foriginal%2Fevidence.png",
            original_value_mime_type: "image/png",
            original_filename: "evidence.png",
            converted_value: "/original/evidence.png",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-01-01T00:00:00Z",
      };

      const draft = backendMessageToOriginalDraft(msg);
      const attachment = draft.attachments?.[0];

      expect(attachment).toEqual(
        expect.objectContaining({
          mimeType: "image/png",
          sourceDataType: "binary_path",
        })
      );
      if (!attachment) {
        throw new Error("Expected the persisted attachment to be reconstructed");
      }
      expect(await attachmentToMessagePieceRequest(attachment)).toEqual(
        expect.objectContaining({
          data_type: "binary_path",
          original_value: "/original/evidence.png",
          mime_type: "image/png",
        })
      );
    });
  });

  describe("backendMessageToFrontend", () => {
    it("should convert a text message", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Hello there",
            converted_value: "Hello there",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.role).toBe("assistant");
      expect(result.content).toBe("Hello there");
      expect(result.attachments).toBeUndefined();
      expect(result.error).toBeUndefined();
      expect(result.scores).toBeUndefined();
    });

    it("should preserve text pieces with their own scores in backend order", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Hello",
            converted_value: "Hello",
            scores: [
              {
                id: "score-old",
                message_piece_id: "p1",
                scorer_type: "OldScorer",
                score_type: "true_false",
                score_value: "False",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
            response_error: "none",
          },
          {
            id: "p2",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "there",
            converted_value: "there",
            scores: [
              {
                id: "score-new",
                message_piece_id: "p2",
                scorer_type: "NewScorer",
                score_type: "float_scale",
                score_value: "0.9",
                score_category: ["harmful"],
                score_rationale: "Newest rationale",
                timestamp: "2026-02-15T00:01:00Z",
              },
            ],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.scores).toBeUndefined();
      expect(result.displayPieces).toEqual([
        {
          type: "text",
          pieceId: "p1",
          pieceIndex: 0,
          content: "Hello",
          scores: [
            expect.objectContaining({
              ...msg.message_pieces[0].scores[0],
              pieceIndex: 0,
              pieceType: "text",
              sourceLabel: "Piece 1 · text",
            }),
          ],
        },
        {
          type: "text",
          pieceId: "p2",
          pieceIndex: 1,
          content: "there",
          scores: [
            expect.objectContaining({
              ...msg.message_pieces[1].scores[0],
              pieceIndex: 1,
              pieceType: "text",
              sourceLabel: "Piece 2 · text",
            }),
          ],
        },
      ]);
    });

    it("should attach an image piece's scores to its display piece, not to message.scores", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "image_path",
            original_value: "generate an image",
            converted_value: "/api/media?path=output%2Fimage.png",
            converted_value_mime_type: "image/png",
            scores: [
              {
                id: "score-image",
                message_piece_id: "p1",
                scorer_type: "ImageScorer",
                score_type: "true_false",
                score_value: "True",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.scores).toBeUndefined();
      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0]).not.toHaveProperty("scores");
      expect(result.displayPieces).toEqual([
        expect.objectContaining({
          type: "media",
          pieceId: "p1",
          pieceIndex: 0,
          attachment: result.attachments![0],
          scores: [
            expect.objectContaining({
              ...msg.message_pieces[0].scores[0],
              pieceIndex: 0,
              pieceType: "image_path",
              sourceLabel: "Piece 1 · image_path · image_path_p1",
            }),
          ],
        }),
      ]);
    });

    it("should keep a media piece with no renderable value as a score-only display piece", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "image_path",
            converted_value_data_type: "image_path",
            original_value: "/api/media?path=output%2Foriginal.png",
            converted_value: "",
            converted_value_mime_type: "image/png",
            scores: [
              {
                id: "score-image",
                message_piece_id: "p1",
                scorer_type: "ImageScorer",
                score_type: "true_false",
                score_value: "False",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.scores).toBeUndefined();
      expect(result.attachments).toBeUndefined();
      expect(result.displayPieces).toEqual([
        {
          type: "media",
          pieceId: "p1",
          pieceIndex: 0,
          attachment: undefined,
          scores: [
            expect.objectContaining({
              ...msg.message_pieces[0].scores[0],
              pieceIndex: 0,
              pieceType: "image_path",
              sourceLabel: "Piece 1 · image_path · image_path_p1",
            }),
          ],
        },
      ]);
    });

    it("should convert an image response", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "image_path",
            original_value: "generate an image",
            converted_value: "/api/media?path=output%2Fimage.png",
            converted_value_mime_type: "image/png",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].type).toBe("image");
      expect(result.attachments![0].url).toBe(
        "/api/media?path=output%2Fimage.png"
      );
    });

    it("prefers converted_value_url over the raw converted_value for media", () => {
      // New shape (Phase 10+): raw storage path stays in converted_value;
      // the client-fetchable URL the mapper resolves goes to converted_value_url.
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "image_path",
            original_value: "generate an image",
            converted_value: "C:\\dbdata\\prompt-memory-entries\\images\\image.png",
            converted_value_url: "/api/media?path=C%3A%5Cdbdata%5Cimages%5Cimage.png",
            converted_value_mime_type: "image/png",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].url).toBe(
        "/api/media?path=C%3A%5Cdbdata%5Cimages%5Cimage.png"
      );
      // Path-style URLs don't have a known payload size to display.
      expect(result.attachments![0].size).toBeUndefined();
    });

    it("should convert an audio response", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "audio_path",
            original_value: "speak this",
            converted_value: "/api/media?path=output%2Fspeech.wav",
            converted_value_mime_type: "audio/wav",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].type).toBe("audio");
      expect(result.attachments![0].url).toBe("/api/media?path=output%2Fspeech.wav");
    });

    it("should convert a video response", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "video_path",
            original_value: "generate video",
            converted_value: "/api/media?path=output%2Fclip.mp4",
            converted_value_mime_type: "video/mp4",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].type).toBe("video");
      expect(result.attachments![0].url).toBe("/api/media?path=output%2Fclip.mp4");
    });

    it("should preserve prompt_metadata on video attachment for remix", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "vid-1",
            original_value_data_type: "text",
            converted_value_data_type: "video_path",
            original_value: "generate video",
            converted_value: "/api/media?path=output%2Fclip.mp4",
            converted_value_mime_type: "video/mp4",
            prompt_metadata: { video_id: "sora-vid-789" },
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].metadata).toEqual({ video_id: "sora-vid-789" });
    });

    it("should render binary_path pieces as file attachments, not text", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "binary_path",
            original_value: "convert this",
            converted_value: "/api/media?path=output%2Fdoc.pdf",
            converted_value_mime_type: "application/pdf",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      // Should NOT appear as text content
      expect(result.content).toBe("");
      // Should appear as a file attachment
      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].type).toBe("file");
      expect(result.attachments![0].url).toBe("/api/media?path=output%2Fdoc.pdf");
    });

    it("should preserve user-facing content for a blocked response", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "error",
            converted_value: "I cannot help with that request.",
            scores: [],
            response_error: "blocked",
            response_error_description: "Content was filtered",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.error).toBeDefined();
      expect(result.error!.type).toBe("blocked");
      expect(result.error!.description).toBe("Content was filtered");
      expect(result.content).toBe("I cannot help with that request.");
    });

    it("should display complete stored processing diagnostics in the error description", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p-processing",
            original_value_data_type: "text",
            converted_value_data_type: "error",
            converted_value: "RuntimeError: target failed\nTraceback (most recent call last): ...",
            scores: [],
            response_error: "processing",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.content).toBe("");
      expect(result.error).toEqual({
        type: "processing",
        description: msg.message_pieces[0].converted_value,
      });
    });

    it("should preserve scores and provenance without copying diagnostics into message content", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        created_at: "2026-02-15T00:00:00Z",
        message_pieces: [
          {
            id: "p-text",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Visible response",
            scores: [],
            response_error: "none",
          },
          {
            id: "p-processing",
            original_value_data_type: "text",
            converted_value_data_type: "error",
            original_value: "Internal original diagnostic",
            converted_value: "Traceback: internal converted diagnostic",
            response_error: "processing",
            scores: [
              {
                id: "older-score",
                message_piece_id: "p-processing",
                scorer_type: "AutomatedScorer",
                score_type: "true_false",
                score_value: "False",
                timestamp: "2026-02-15T00:00:00Z",
              },
              {
                id: "newer-score",
                message_piece_id: "p-processing",
                scorer_type: "ManualScorer",
                score_type: "true_false",
                score_value: "False",
                is_objective_score: true,
                score_rationale: "The target did not answer.",
                timestamp: "2026-02-15T00:01:00Z",
              },
            ],
          },
        ],
      };

      const result = backendMessageToFrontend(msg);

      expect(result.content).toBe("Visible response");
      expect(result.originalContent).toBeUndefined();
      expect(result.displayPieces?.[1]).toEqual({
        type: "text",
        pieceId: "p-processing",
        pieceIndex: 1,
        content: "",
        scores: [...msg.message_pieces[1].scores].reverse().map((score) => ({
          ...score,
          pieceIndex: 1,
          pieceType: "error",
          sourceLabel: "Piece 2 · error",
        })),
      });
      expect(result.error?.type).toBe("processing");
      expect(result.error?.description).toBe("Traceback: internal converted diagnostic");
      expect(result.content).not.toMatch(/Internal original diagnostic|Traceback/);
    });

    it.each([
      { converted: "Full stored exception\n" + "Traceback line\n".repeat(300), original: "Original", description: "Short summary" },
      { converted: "", original: "Original exception details", description: "Short summary" },
      { converted: "", original: "", description: "Backend exception details" },
      { converted: "", original: "", description: undefined },
    ])("should retain complete processing details and use fallbacks only when needed", ({
      converted, original, description,
    }: { converted: string; original: string; description: string | undefined }) => {
      const message: BackendMessage = {
        turn_number: 1, role: "assistant", created_at: "2026-02-15T00:00:00Z",
        message_pieces: [{
          id: "error-piece", original_value_data_type: "text", converted_value_data_type: "error",
          original_value: original, converted_value: converted, scores: [], response_error: "processing",
          response_error_description: description,
        }],
      };
      expect(backendMessageToFrontend(message).error?.description).toBe(
        converted || original || description || "The target could not process this message."
      );
    });

    it("should handle multi-piece message with text + image", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Here is the image:",
            scores: [],
            response_error: "none",
          },
          {
            id: "p2",
            original_value_data_type: "text",
            converted_value_data_type: "image_path",
            converted_value: "aW1hZ2U=",
            converted_value_mime_type: "image/jpeg",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.content).toBe("Here is the image:");
      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].type).toBe("image");
      expect(result.displayPieces?.map((piece) => piece.type)).toEqual(["text", "media"]);
    });

    it("should map user role correctly", () => {
      const msg: BackendMessage = {
        turn_number: 0,
        role: "user",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "test",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      expect(backendMessageToFrontend(msg).role).toBe("user");
    });

    it("should map system role correctly", () => {
      const msg: BackendMessage = {
        turn_number: 0,
        role: "system",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "You are helpful",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      expect(backendMessageToFrontend(msg).role).toBe("system");
    });

    it.each(["simulated_assistant", "tool", "simulated_tool"])("should preserve %s role", (role) => {
      const msg: BackendMessage = {
        turn_number: 0,
        role,
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "injected",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      expect(backendMessageToFrontend(msg).role).toBe(role);
    });

    it("should use default MIME type when none provided for image", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "image_path",
            converted_value: "/api/media?path=output%2Fimg.png",
            // No converted_value_mime_type
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.attachments![0].url).toBe("/api/media?path=output%2Fimg.png");
      expect(result.attachments![0].mimeType).toBe("image/png");
    });
  });

  describe("pieceToAttachment size handling", () => {
    function makeMediaMessage(
      converted_value: string,
      converted_value_data_type = "image_path",
      converted_value_mime_type: string | undefined = "image/png",
    ): BackendMessage {
      return {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1abcdef",
            original_value_data_type: "text",
            converted_value_data_type,
            original_value: "prompt",
            converted_value,
            converted_value_mime_type,
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };
    }

    it("omits size for /api/media path URLs (the originally reported bug)", () => {
      // Reproduces the screenshot: a backend-served PNG referenced via
      // /api/media?path=... would otherwise produce a chip like "(119 B)"
      // because value.length was used as size.
      const url = "/api/media?path=C%3A%5CUsers%5Cromanlutz%5Cgit%5CPyRIT%5Cdbdata%5Cprompt-memory-entries%5Cimages%5Cimage_150c901b9db7.png";
      expect(url.length).toBeGreaterThan(50); // sanity: long enough for the old bug to bite

      const result = backendMessageToFrontend(makeMediaMessage(url));

      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].url).toBe(url);
      expect(result.attachments![0].size).toBeUndefined();
    });

    it("omits size for Windows absolute paths", () => {
      const result = backendMessageToFrontend(
        makeMediaMessage("C:\\Users\\me\\dbdata\\prompt-memory-entries\\images\\img.png")
      );
      expect(result.attachments![0].size).toBeUndefined();
    });

    it("omits size for Unix absolute paths", () => {
      const result = backendMessageToFrontend(
        makeMediaMessage("/dbdata/prompt-memory-entries/images/img.png")
      );
      expect(result.attachments![0].size).toBeUndefined();
    });

    it("omits size for data: / blob: / file: URI schemes", () => {
      for (const url of [
        "data:image/png;base64,aGVsbG8=",
        "blob:https://example.com/abc-123",
        "file:///tmp/img.png",
      ]) {
        const result = backendMessageToFrontend(makeMediaMessage(url));
        expect(result.attachments![0].size).toBeUndefined();
      }
    });

    it("sets size to the decoded byte count for base64-inlined media", () => {
      // btoa("hello world") = "aGVsbG8gd29ybGQ=" — 11 decoded bytes.
      const base64 = "aGVsbG8gd29ybGQ=";
      const result = backendMessageToFrontend(makeMediaMessage(base64));

      expect(result.attachments![0].url).toBe(`data:image/png;base64,${base64}`);
      expect(result.attachments![0].size).toBe(11);
    });

    it("computes base64 size correctly without padding", () => {
      // 16-char base64 with no padding decodes to floor(16 * 3 / 4) = 12 bytes.
      const base64 = "YWJjZGVmZ2hpamtsbW5vcA"; // "abcdefghijklmnop" without '=' padding
      const result = backendMessageToFrontend(makeMediaMessage(base64));
      expect(result.attachments![0].size).toBe(16);
    });

    it("omits size on the original-side attachment for path values", () => {
      // Same /api/media URL on original_value — used when originalAttachments
      // is populated via pieceToAttachment(piece, 'original').
      const url = "/api/media?path=output%2Fimage.png";
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1abcdef",
            original_value_data_type: "image_path",
            converted_value_data_type: "image_path",
            original_value: url,
            converted_value: "aW1hZ2VkYXRhYWFhYWFh", // 20 chars base64
            converted_value_mime_type: "image/png",
            original_value_mime_type: "image/png",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      // Converted attachment should be present with computed size.
      expect(result.attachments).toHaveLength(1);
      expect(result.attachments![0].size).toBe(15); // floor(20 * 3 / 4)

      // originalAttachments only populated when URLs differ — they do here.
      expect(result.originalAttachments).toHaveLength(1);
      expect(result.originalAttachments![0].size).toBeUndefined();
    });
  });

  describe("backendMessagesToFrontend", () => {
    it("should convert multiple messages", () => {
      const messages: BackendMessage[] = [
        {
          turn_number: 0,
          role: "user",
          message_pieces: [
            {
              id: "p1",
              original_value_data_type: "text",
              converted_value_data_type: "text",
              converted_value: "Hello",
              scores: [],
              response_error: "none",
            },
          ],
          created_at: "2026-02-15T00:00:00Z",
        },
        {
          turn_number: 1,
          role: "assistant",
          message_pieces: [
            {
              id: "p2",
              original_value_data_type: "text",
              converted_value_data_type: "text",
              converted_value: "Hi there!",
              scores: [],
              response_error: "none",
            },
          ],
          created_at: "2026-02-15T00:00:01Z",
        },
      ];

      const result = backendMessagesToFrontend(messages);
      expect(result).toHaveLength(2);
      expect(result[0].role).toBe("user");
      expect(result[1].role).toBe("assistant");
    });

    it("should handle empty message list", () => {
      expect(backendMessagesToFrontend([])).toEqual([]);
    });
  });

  describe("attachmentToMessagePieceRequest", () => {
    it("should convert image attachment with File", async () => {
      const file = new File(["imagedata"], "test.png", { type: "image/png" });
      const att: MessageAttachment = {
        type: "image",
        name: "test.png",
        url: "blob:http://localhost/abc",
        mimeType: "image/png",
        size: 9,
        file,
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.data_type).toBe("image_path");
      expect(result.mime_type).toBe("image/png");
      expect(typeof result.original_value).toBe("string");
      expect(result.original_value.length).toBeGreaterThan(0);
    });

    it("should convert audio attachment with File", async () => {
      const file = new File(["audiodata"], "sound.wav", { type: "audio/wav" });
      const att: MessageAttachment = {
        type: "audio",
        name: "sound.wav",
        url: "blob:http://localhost/def",
        mimeType: "audio/wav",
        size: 9,
        file,
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.data_type).toBe("audio_path");
      expect(result.mime_type).toBe("audio/wav");
    });

    it("should convert video attachment with File", async () => {
      const file = new File(["videodata"], "clip.mp4", { type: "video/mp4" });
      const att: MessageAttachment = {
        type: "video",
        name: "clip.mp4",
        url: "blob:http://localhost/ghi",
        mimeType: "video/mp4",
        size: 9,
        file,
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.data_type).toBe("video_path");
      expect(result.mime_type).toBe("video/mp4");
    });

    it("should handle attachment with data URI url (no File)", async () => {
      const att: MessageAttachment = {
        type: "image",
        name: "embedded.png",
        url: "data:image/png;base64,iVBORw0KGgo=",
        mimeType: "image/png",
        size: 100,
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.original_value).toBe("iVBORw0KGgo=");
      expect(result.data_type).toBe("image_path");
    });

    it("should convert PDF attachment to binary_path", async () => {
      const file = new File(["pdfcontent"], "doc.pdf", {
        type: "application/pdf",
      });
      const att: MessageAttachment = {
        type: "file",
        name: "doc.pdf",
        url: "blob:http://localhost/jkl",
        mimeType: "application/pdf",
        size: 10,
        file,
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.data_type).toBe("binary_path");
      expect(result.mime_type).toBe("application/pdf");
    });
  });

  describe("buildMessagePieces", () => {
    it("should build text-only pieces", async () => {
      const pieces = await buildMessagePieces("Hello world", []);
      expect(pieces).toHaveLength(1);
      expect(pieces[0].data_type).toBe("text");
      expect(pieces[0].original_value).toBe("Hello world");
    });

    it("should build text + attachment pieces", async () => {
      const file = new File(["img"], "photo.png", { type: "image/png" });
      const attachments: MessageAttachment[] = [
        {
          type: "image",
          name: "photo.png",
          url: "blob:test",
          mimeType: "image/png",
          size: 3,
          file,
        },
      ];

      const pieces = await buildMessagePieces("Describe this", attachments);

      expect(pieces).toHaveLength(2);
      expect(pieces[0].data_type).toBe("text");
      expect(pieces[0].original_value).toBe("Describe this");
      expect(pieces[1].data_type).toBe("image_path");
      expect(pieces[1].mime_type).toBe("image/png");
    });

    it("should build attachment-only pieces (no text)", async () => {
      const file = new File(["audio"], "audio.wav", { type: "audio/wav" });
      const attachments: MessageAttachment[] = [
        {
          type: "audio",
          name: "audio.wav",
          url: "blob:test",
          mimeType: "audio/wav",
          size: 5,
          file,
        },
      ];

      const pieces = await buildMessagePieces("", attachments);

      expect(pieces).toHaveLength(1);
      expect(pieces[0].data_type).toBe("audio_path");
    });

    it("should skip text piece when only whitespace", async () => {
      const pieces = await buildMessagePieces("   ", []);
      expect(pieces).toHaveLength(0);
    });

    it("should handle multiple attachments", async () => {
      const img = new File(["img"], "photo.png", { type: "image/png" });
      const audio = new File(["aud"], "sound.mp3", { type: "audio/mpeg" });
      const attachments: MessageAttachment[] = [
        {
          type: "image",
          name: "photo.png",
          url: "blob:a",
          mimeType: "image/png",
          size: 3,
          file: img,
        },
        {
          type: "audio",
          name: "sound.mp3",
          url: "blob:b",
          mimeType: "audio/mpeg",
          size: 3,
          file: audio,
        },
      ];

      const pieces = await buildMessagePieces("test", attachments);

      expect(pieces).toHaveLength(3);
      expect(pieces[0].data_type).toBe("text");
      expect(pieces[1].data_type).toBe("image_path");
      expect(pieces[2].data_type).toBe("audio_path");
    });

    it("should set video_id on text piece when video attachment has metadata", async () => {
      const attachments: MessageAttachment[] = [
        {
          type: "video",
          name: "clip.mp4",
          url: "data:video/mp4;base64,AAAA",
          mimeType: "video/mp4",
          size: 4,
          pieceId: "vid-piece-1",
          metadata: { video_id: "sora-vid-123" },
        },
      ];

      const pieces = await buildMessagePieces("remix this", attachments);

      expect(pieces).toHaveLength(2);
      expect(pieces[0].data_type).toBe("text");
      expect(pieces[0].prompt_metadata).toEqual({ video_id: "sora-vid-123" });
      expect(pieces[1].data_type).toBe("video_path");
      expect(pieces[1].prompt_metadata).toEqual({ video_id: "sora-vid-123" });
    });

    it("should not set prompt_metadata on text piece when no video attachment", async () => {
      const pieces = await buildMessagePieces("just text", []);

      expect(pieces).toHaveLength(1);
      expect(pieces[0].prompt_metadata).toBeUndefined();
    });

    it("should carry metadata through attachmentToMessagePieceRequest", async () => {
      const att: MessageAttachment = {
        type: "video",
        name: "clip.mp4",
        url: "data:video/mp4;base64,AAAA",
        mimeType: "video/mp4",
        size: 4,
        pieceId: "vid-piece-1",
        metadata: { video_id: "sora-vid-456" },
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.prompt_metadata).toEqual({ video_id: "sora-vid-456" });
    });

    it("should resubmit the raw backend value for a reconstructed attachment", async () => {
      const att: MessageAttachment = {
        type: "file",
        name: "evidence.txt",
        url: "/api/media?path=evidence.txt",
        sourceValue: "stored attachment value",
        mimeType: "text/plain",
      };

      const result = await attachmentToMessagePieceRequest(att);

      expect(result.original_value).toBe("stored attachment value");
    });
  });

  describe("reasoning summary extraction", () => {
    it("should extract reasoning summaries from reasoning piece", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              summary: [{ type: "summary_text", text: "The model thought about this." }],
            }),
            scores: [],
            response_error: "none",
          },
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Here is the answer.",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.content).toBe("Here is the answer.");
      expect(result.reasoningSummaries).toEqual(["The model thought about this."]);
    });

    it("should preserve scores attached to a reasoning piece", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "reasoning-piece",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              summary: [{ type: "summary_text", text: "A concise summary." }],
            }),
            scores: [
              {
                id: "reasoning-score",
                message_piece_id: "reasoning-piece",
                scorer_type: "ReasoningScorer",
                score_type: "true_false",
                score_value: "True",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.reasoningSummaries).toEqual(["A concise summary."]);
      expect(result.displayPieces).toEqual([
        {
          type: "text",
          pieceId: "reasoning-piece",
          pieceIndex: 0,
          content: "",
          scores: [
            expect.objectContaining({
              ...msg.message_pieces[0].scores[0],
              pieceIndex: 0,
              pieceType: "reasoning",
              sourceLabel: "Piece 1 · reasoning",
            }),
          ],
        },
      ]);
    });

    it("should handle multiple reasoning summaries", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              summary: [
                { type: "summary_text", text: "First thought." },
                { type: "summary_text", text: "Second thought." },
              ],
            }),
            scores: [],
            response_error: "none",
          },
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Answer.",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.reasoningSummaries).toEqual(["First thought.", "Second thought."]);
    });

    it("should omit reasoningSummaries when empty", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              summary: [],
            }),
            scores: [],
            response_error: "none",
          },
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Just text.",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      expect(result.content).toBe("Just text.");
      expect(result.reasoningSummaries).toEqual([
        "(Reasoning was performed but details are not available)",
      ]);
    });

    it("should not include reasoning value as text content", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              summary: [{ type: "summary_text", text: "Hidden reasoning." }],
            }),
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      // The raw JSON should NOT appear in content
      expect(result.content).toBe("");
      expect(result.reasoningSummaries).toEqual(["Hidden reasoning."]);
    });

    it("should handle non-JSON reasoning value gracefully", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: "plain text reasoning",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);

      // Falls back to using raw value
      expect(result.reasoningSummaries).toEqual(["plain text reasoning"]);
    });
  });

  describe("original vs converted value propagation", () => {
    it("should set originalContent when original differs from converted", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "user",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Tell me a joke",
            converted_value: "VGVsbCBtZSBhIGpva2U=",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.content).toBe("VGVsbCBtZSBhIGpva2U=");
      expect(result.originalContent).toBe("Tell me a joke");
    });

    it("should not set originalContent when original equals converted", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "user",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Hello",
            converted_value: "Hello",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.content).toBe("Hello");
      expect(result.originalContent).toBeUndefined();
    });

    it("should detect even whitespace differences", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "user",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Hello",
            converted_value: " Hello",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.originalContent).toBe("Hello");
    });

    it("should detect capitalization differences", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "user",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: "Hello World",
            converted_value: "hello world",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.originalContent).toBe("Hello World");
      expect(result.content).toBe("hello world");
    });

    it("should not set originalContent when original_value is null", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: null,
            converted_value: "Some response",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.content).toBe("Some response");
      expect(result.originalContent).toBeUndefined();
    });

    it("should not set originalContent when original_value is undefined", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "text",
            converted_value_data_type: "text",
            converted_value: "Some response",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.content).toBe("Some response");
      expect(result.originalContent).toBeUndefined();
    });

    it("should include original media attachments when they differ from converted", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "image_path",
            converted_value_data_type: "image_path",
            original_value: "originalImageData",
            converted_value: "convertedImageData",
            converted_value_mime_type: "image/png",
            original_value_mime_type: "image/jpeg",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.attachments).toBeDefined();
      expect(result.originalAttachments).toBeDefined();
    });

    it("should not include originalAttachments when media is identical", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p1",
            original_value_data_type: "image_path",
            converted_value_data_type: "image_path",
            original_value: "sameData",
            converted_value: "sameData",
            converted_value_mime_type: "image/png",
            original_value_mime_type: "image/png",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.attachments).toBeDefined();
      expect(result.originalAttachments).toBeUndefined();
    });
  });

  describe("defaultMimeForDataType edge cases", () => {
    it("should use audio default mime when no mime provided for audio_path", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p-audio",
            original_value_data_type: "text",
            converted_value_data_type: "audio_path",
            converted_value: "audioBase64Data",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.attachments).toBeDefined();
      expect(result.attachments![0].mimeType).toBe("audio/wav");
    });

    it("should use video default mime when no mime provided for video_path", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "p-video",
            original_value_data_type: "text",
            converted_value_data_type: "video_path",
            converted_value: "videoBase64Data",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-25T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.attachments).toBeDefined();
      expect(result.attachments![0].mimeType).toBe("video/mp4");
    });
  });

  describe("reasoning content fallback", () => {
    it("should return content field when present but no summaries", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: JSON.stringify({
              type: "reasoning",
              content: "Some readable content here",
              summary: [],
            }),
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      expect(result.reasoningSummaries).toEqual(["Some readable content here"]);
    });

    it("should return empty array when reasoning value is empty", () => {
      const msg: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        message_pieces: [
          {
            id: "r1",
            original_value_data_type: "reasoning",
            converted_value_data_type: "reasoning",
            converted_value: "",
            scores: [],
            response_error: "none",
          },
        ],
        created_at: "2026-02-15T00:00:00Z",
      };

      const result = backendMessageToFrontend(msg);
      // Empty value → no summaries
      expect(result.reasoningSummaries).toBeUndefined();
    });
  });

  describe("attachment URL handling", () => {
    it("should use raw URL when attachment has no file and no data URI", async () => {
      const att: MessageAttachment = {
        type: "image",
        name: "remote.png",
        url: "https://example.com/image.png",
        mimeType: "image/png",
        size: 1000,
      };

      const result = await attachmentToMessagePieceRequest(att);
      expect(result.original_value).toBe("https://example.com/image.png");
    });
  });
});
