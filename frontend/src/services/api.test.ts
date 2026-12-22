// Mock axios before importing the module. The instance is callable, like a
// real Axios instance, so the 401 handler can replay a request through it.
jest.mock("axios", () => ({
  create: jest.fn(() => Object.assign(jest.fn(), {
    get: jest.fn(),
    post: jest.fn(),
    put: jest.fn(),
    delete: jest.fn(),
    getUri: jest.fn((config: { url: string }) => config.url),
    interceptors: {
      request: { use: jest.fn() },
      response: { use: jest.fn() },
    },
  })),
}));

jest.mock("./compatibility", () => {
  const actual = jest.requireActual<typeof import("./compatibility")>("./compatibility");
  return { ...actual, compatibility: new actual.CompatibilityStore(`1.2.0.dev0+g${"a".repeat(40)}`) };
});

import {
  apiClient,
  agentApi,
  authApi,
  healthApi,
  mediaApi,
  initializersApi,
  versionApi,
  configurationApi,
  targetsApi,
  techniquesApi,
  convertersApi,
  scorersApi,
  savedEntriesApi,
  savedRecipesApi,
  attacksApi,
  labelsApi,
  scenariosApi,
  operationsApi,
  scenarioPresetsApi,
  scenarioSuitesApi,
  datasetsApi,
  analyticsApi,
  promptGenerationsApi,
  promptGeneratorsApi,
  setMsalInstance,
} from "./api";
import { compatibility, COMPATIBILITY_HEADER } from "./compatibility";
import { toApiError } from "./errors";
import { makeAnalyticsFacets, makeAnalyticsReport, makeAnalyticsResults } from "@/test-utils/analyticsFixtures";
import { DEFAULT_FINDING_FIELDS_FIXTURE } from "@/test-utils/findingFieldsFixtures";
import type { AttackFindingListResponse, FindingExportRequest } from "@/types";
import { makeTarget } from "@/test-utils/targetFixtures";
import { DEFAULT_ANALYTICS_VIEW } from "@/utils/attackAnalytics";

describe("api service", () => {
  it("should stage media without creating or sending a message", async () => {
    const request = { data_type: "image_path", content: "aW1hZ2U=", mime_type: "image/png" };
    const response = { value: "/stored/image.png" };
    jest.mocked(apiClient.post).mockResolvedValueOnce({ data: response });
    expect(await mediaApi.upload(request)).toEqual(response);
    expect(apiClient.post).toHaveBeenCalledWith("/media/uploads", request);
  });

  it("sends the user's token only with media endpoint downloads", async () => {
    const fetchMock = jest.fn().mockResolvedValue({ ok: true });
    const originalFetch = global.fetch;
    global.fetch = fetchMock;
    setMsalInstance({
      getActiveAccount: () => ({ username: "user" }),
      acquireTokenSilent: jest.fn().mockResolvedValue({ accessToken: "media-token" }),
    } as unknown as Parameters<typeof setMsalInstance>[0]);
    try {
      const signed = "/api/media?path=%2Fdbdata%2Fpic.png&expires=1&signature=abc";
      const blob = "https://account.blob.core.windows.net/results/pic.png?sig=abc";
      await mediaApi.fetchFile(signed);
      await mediaApi.fetchFile(blob);
      await mediaApi.fetchFile("data:image/png;base64,AA==");

      expect(fetchMock.mock.calls).toEqual([
        [signed, { headers: { Authorization: "Bearer media-token" } }],
        [blob],
        ["data:image/png;base64,AA=="],
      ]);
    } finally {
      setMsalInstance(null);
      global.fetch = originalFetch;
    }
  });

  describe("operationsApi", () => {
    it("gets finding fields", async () => {
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: DEFAULT_FINDING_FIELDS_FIXTURE });
      expect(await operationsApi.getFindingFields()).toEqual(DEFAULT_FINDING_FIELDS_FIXTURE);
      expect(apiClient.get).toHaveBeenCalledWith("/operations/finding-fields");
    });
    it("gets an operation's finding fields", async () => {
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: DEFAULT_FINDING_FIELDS_FIXTURE });
      expect(await operationsApi.getFindingFields("a/b")).toEqual(DEFAULT_FINDING_FIELDS_FIXTURE);
      expect(apiClient.get).toHaveBeenCalledWith("/operations/a%2Fb/finding-fields");
    });
    it("encodes evidence scope, searches literally, and preserves duplicate feedback", async () => {
      const page = { items: [], has_more: false, next_offset: null };
      (apiClient.get as jest.Mock).mockResolvedValue({ data: page });
      expect(await operationsApi.listFindings("a/b", { limit: 20, offset: 0, title: "%_" })).toEqual(page);
      expect(apiClient.get).toHaveBeenCalledWith("/operations/a%2Fb/findings", {
        params: { limit: 20, offset: 0, title: "%_" },
      });
      const request = { attack_result_id: "attack", conversation_id: "conversation" };
      const result = { item: { id: "evidence" }, created: false };
      (apiClient.post as jest.Mock).mockResolvedValue({ data: result });
      expect(await operationsApi.attachFindingEvidence("a/b", "c/d", request)).toEqual(result);
      expect(apiClient.post).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd/evidence", request);
      expect(await operationsApi.listFindingEvidence("a/b", "c/d", { limit: 20, offset: 20 })).toEqual(page);
      expect(apiClient.get).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd/evidence", {
        params: { limit: 20, offset: 20 },
      });
      await operationsApi.detachFindingEvidence("a/b", "c/d", "e/f");
      expect(apiClient.delete).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd/evidence/e%2Ff");
    });
    it("nests finding requests under an encoded operation ID", async () => {
      const request = { title: "Assessment", severity: "low", field_values: { description: "Notes" } };
      const update = { ...request, expected_version: 3, keep_retired_keys: ["retired_owner"], remove_retired_keys: ["contoso_ticket"] };
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: { name: "Case" } });
      await operationsApi.create({ name: " Case / α% " });
      expect(apiClient.post).toHaveBeenCalledWith("/operations", { name: " Case / α% " });
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: request });
      expect(await operationsApi.createFinding("a/b", request)).toEqual(request);
      expect(apiClient.post).toHaveBeenCalledWith("/operations/a%2Fb/findings", request);
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: { items: [], has_more: false, next_offset: null } });
      await operationsApi.listFindings("a/b", { limit: 20, offset: 0 });
      expect(apiClient.get).toHaveBeenCalledWith("/operations/a%2Fb/findings", {
        params: { limit: 20, offset: 0 },
      });
      (apiClient.put as jest.Mock).mockResolvedValueOnce({ data: request });
      expect(await operationsApi.updateFinding("a/b", "c/d", update)).toEqual(request);
      expect(apiClient.put).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd", update);
      (apiClient.delete as jest.Mock).mockResolvedValueOnce({ data: undefined });
      expect(await operationsApi.deleteFinding("a/b", "c/d")).toBeUndefined();
      expect(apiClient.delete).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd");
    });
    it("filters sub-findings and replaces a finding's paths under encoded IDs", async () => {
      const page = { items: [], has_more: false, next_offset: null };
      (apiClient.get as jest.Mock).mockResolvedValue({ data: page });
      await operationsApi.listFindings("a/b", { limit: 100, offset: 0, parent_finding_id: "c/d" });
      expect(apiClient.get).toHaveBeenCalledWith("/operations/a%2Fb/findings", {
        params: { limit: 100, offset: 0, parent_finding_id: "c/d" },
      });
      await operationsApi.listFindings("a/b", { limit: 20, offset: 0, top_level: true });
      expect(apiClient.get).toHaveBeenLastCalledWith("/operations/a%2Fb/findings", {
        params: { limit: 20, offset: 0, top_level: true },
      });
      const request = { paths: [{ name: "Credential theft", steps: ["e", "f"] }] };
      const saved = { id: "c/d", paths: [{ id: "path", name: "Credential theft", steps: ["e", "f"], complete: false }] };
      (apiClient.put as jest.Mock).mockResolvedValueOnce({ data: saved });
      expect(await operationsApi.replaceFindingPaths("a/b", "c/d", request)).toEqual(saved);
      expect(apiClient.put).toHaveBeenCalledWith("/operations/a%2Fb/findings/c%2Fd/paths", request);
    });
    it("downloads the explicitly selected findings as a cancellable file", async () => {
      const request: FindingExportRequest = {
        finding_ids: ["11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"],
        format: "markdown",
        dashboard_origin: "https://pyrit.example.test",
      };
      const blob = new Blob(["# Findings"], { type: "text/markdown" });
      const controller = new AbortController();
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: blob });
      expect(await operationsApi.exportFindings("a/b", request, controller.signal)).toBe(blob);
      expect(apiClient.post).toHaveBeenCalledWith(
        "/operations/a%2Fb/findings/export",
        request,
        { responseType: "blob", signal: controller.signal },
      );
    });
  });
  // Interceptor functions are registered at module-load time.
  // Capture them before beforeEach's clearAllMocks wipes the call records.
  const requestInterceptor = (apiClient.interceptors.request.use as jest.Mock).mock.calls[0]?.[0];
  const [responseOnSuccess, responseOnError] =
    (apiClient.interceptors.response.use as jest.Mock).mock.calls[0] ?? [];

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe("authApi", () => {
    it("should read current administrator access", async () => {
      const response = { data: { isAdmin: true } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(authApi.getAccess()).resolves.toEqual(response.data);
      expect(apiClient.get).toHaveBeenCalledWith("/auth/access");
    });
  });

  describe("promptGeneratorsApi", () => {
    it("lists generators and the ASSERT templates with cancellation", async () => {
      const controller = new AbortController();
      (apiClient.get as jest.Mock).mockResolvedValue({ data: { items: [] } });

      await expect(promptGeneratorsApi.list(controller.signal)).resolves.toEqual({ items: [] });
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generators", { signal: controller.signal });
      await promptGeneratorsApi.listAssertBehaviors(controller.signal);
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generators/assert/behaviors", { signal: controller.signal });
      await promptGeneratorsApi.listAssertSuites();
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generators/assert/suites", { signal: undefined });
    });
  });

  describe("promptGenerationsApi", () => {
    const createRequest = {
      generator: "assert",
      dataset_name: "returns_policy",
      request: { behavior_name: "returns" },
      targets: { generation: "gpt" },
      pause_for_review: true,
    };

    it("reads, creates, checks, and deletes generations under encoded IDs", async () => {
      const detail = { id: "a/b", status: "queued" };
      const controller = new AbortController();
      (apiClient.get as jest.Mock).mockResolvedValue({ data: detail });
      (apiClient.post as jest.Mock).mockResolvedValue({ data: detail });
      (apiClient.delete as jest.Mock).mockResolvedValue({ data: undefined });

      await promptGenerationsApi.list(controller.signal);
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generations", { signal: controller.signal });
      await expect(promptGenerationsApi.get("a/b", controller.signal)).resolves.toEqual(detail);
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generations/a%2Fb", { signal: controller.signal });
      await promptGenerationsApi.create(createRequest);
      expect(apiClient.post).toHaveBeenCalledWith("/prompt-generations", createRequest);
      await promptGenerationsApi.preflight(createRequest, controller.signal);
      expect(apiClient.post).toHaveBeenCalledWith("/prompt-generations/preflight", createRequest, { signal: controller.signal });
      await promptGenerationsApi.remove("a/b");
      expect(apiClient.delete).toHaveBeenCalledWith("/prompt-generations/a%2Fb");
    });

    it("queues a batch that shares settings", async () => {
      const batch = {
        generator: "assert",
        label: "Suite",
        items: [{ dataset_name: "suite_returns", request: {} }],
        targets: {},
        pause_for_review: false,
      };
      (apiClient.post as jest.Mock).mockResolvedValue({ data: { items: [] } });

      await expect(promptGenerationsApi.createBatch(batch)).resolves.toEqual({ items: [] });
      expect(apiClient.post).toHaveBeenCalledWith("/prompt-generations/batch", batch);
    });

    it("posts lifecycle actions without a body", async () => {
      (apiClient.post as jest.Mock).mockResolvedValue({ data: { id: "a/b" } });

      await promptGenerationsApi.continueAfterReview("a/b");
      await promptGenerationsApi.cancel("a/b");
      await promptGenerationsApi.retry("a/b");

      expect((apiClient.post as jest.Mock).mock.calls).toEqual([
        ["/prompt-generations/a%2Fb/continue"],
        ["/prompt-generations/a%2Fb/cancel"],
        ["/prompt-generations/a%2Fb/retry"],
      ]);
    });

    it("reads and saves reviews, estimates, and dataset sources", async () => {
      const controller = new AbortController();
      const review = { generation_id: "a/b", stage: "dimensions", payload: {} };
      (apiClient.get as jest.Mock).mockResolvedValue({ data: {} });
      (apiClient.put as jest.Mock).mockResolvedValue({ data: review });

      await promptGenerationsApi.getReview("a/b", controller.signal);
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generations/a%2Fb/review", { signal: controller.signal });
      await expect(promptGenerationsApi.saveReview("a/b", { taxonomy: {} })).resolves.toEqual(review);
      expect(apiClient.put).toHaveBeenCalledWith("/prompt-generations/a%2Fb/review", { payload: { taxonomy: {} } });
      await promptGenerationsApi.getEstimate("a/b");
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generations/a%2Fb/estimate", { signal: undefined });
      await promptGenerationsApi.getRequestFromDataset("x&y", controller.signal);
      expect(apiClient.get).toHaveBeenCalledWith("/prompt-generations/from-dataset", {
        params: { dataset_name: "x&y" },
        signal: controller.signal,
      });
    });
  });

  describe("agentApi", () => {
    it("should start turns, read with a bounded wait after a sequence, and stop a turn", async () => {
      const started = { conversation_id: "c/1", turn_id: "t/1" };
      const request = { message: "Hello", agent_target_registry_name: "agent", operator: "alice" };
      const controller = new AbortController();
      (apiClient.post as jest.Mock).mockResolvedValue({ data: started });
      (apiClient.get as jest.Mock).mockResolvedValue({ data: { messages: [] } });

      expect(await agentApi.startConversation(request)).toEqual(started);
      expect(apiClient.post).toHaveBeenLastCalledWith("/agent/conversations", request);
      expect(await agentApi.startTurn("c/1", request)).toEqual(started);
      expect(apiClient.post).toHaveBeenLastCalledWith("/agent/conversations/c%2F1/turns", request);
      await agentApi.getConversation("c/1", null, controller.signal);
      expect(apiClient.get).toHaveBeenLastCalledWith("/agent/conversations/c%2F1", {
        params: { wait_ms: 1000 }, signal: controller.signal,
      });
      await agentApi.getConversation("c/1", 0);
      expect(apiClient.get).toHaveBeenLastCalledWith("/agent/conversations/c%2F1", {
        params: { after: 0, wait_ms: 1000 }, signal: undefined,
      });
      await agentApi.getConversation("c/1", null, undefined, 0);
      expect(apiClient.get).toHaveBeenLastCalledWith("/agent/conversations/c%2F1", {
        params: { wait_ms: 0 }, signal: undefined,
      });
      await agentApi.stopTurn("c/1", "t/1");
      expect(apiClient.post).toHaveBeenLastCalledWith("/agent/conversations/c%2F1/turns/t%2F1/stop");
    });

    it("should list conversations with one operator parameter per operator", async () => {
      const response = { items: [], pagination: { limit: 50, has_more: false } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: response });

      expect(await agentApi.listConversations({ operators: ["alice", "bob"], limit: 50, cursor: "next" })).toEqual(response);
      expect(apiClient.get).toHaveBeenLastCalledWith("/agent/conversations", {
        params: { operator: ["alice", "bob"], limit: 50, cursor: "next" },
        paramsSerializer: { indexes: null },
      });
    });
  });

  describe("scenarioPresetsApi", () => {
    it("lists definitions without opting in to run-size estimates", async () => {
      const response = { source: "presets", items: [] };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: response });

      await expect(scenarioPresetsApi.list()).resolves.toEqual(response);
      expect(apiClient.get).toHaveBeenCalledWith("/scenario-presets", {
        params: { include_estimates: false },
        signal: undefined,
      });
    });

    it("explicitly opts in to estimates and forwards cancellation", async () => {
      const controller = new AbortController();
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: { source: "presets", items: [] } });

      await scenarioPresetsApi.list(controller.signal, true);

      expect(apiClient.get).toHaveBeenCalledWith("/scenario-presets", {
        params: { include_estimates: true },
        signal: controller.signal,
      });
    });

    it("deletes an encoded name only at the version that was read", async () => {
      (apiClient.delete as jest.Mock).mockResolvedValue({ data: undefined });

      await scenarioPresetsApi.remove("a/b", "v1");
      await scenarioPresetsApi.remove("a/b");

      expect(apiClient.delete).toHaveBeenNthCalledWith(1, "/scenario-presets/a%2Fb", {
        params: { expected_version: "v1" },
      });
      expect(apiClient.delete).toHaveBeenNthCalledWith(2, "/scenario-presets/a%2Fb", {
        params: { expected_version: undefined },
      });
    });
  });

  describe("scenarioSuitesApi", () => {
    it("supports definition CRUD and transient execution APIs with encoded identifiers", async () => {
      const suite = { name: "nightly_suite", schema_version: 1, entries: [] };
      const response = { suite, origin: "stored", version: "v1", entry_statuses: [] };
      const launch = {
        expected_version: "v1",
        entries: [],
        target_name: "objective",
      };
      const execution = { suite_execution_id: "execution/id" };
      const controller = new AbortController();
      (apiClient.get as jest.Mock)
        .mockResolvedValueOnce({ data: response })
        .mockResolvedValueOnce({ data: response })
        .mockResolvedValueOnce({ data: execution });
      (apiClient.post as jest.Mock)
        .mockResolvedValueOnce({ data: response })
        .mockResolvedValue({ data: execution });
      (apiClient.put as jest.Mock).mockResolvedValue({ data: response });
      (apiClient.delete as jest.Mock).mockResolvedValue({ data: undefined });

      await scenarioSuitesApi.list(controller.signal);
      expect(apiClient.get).toHaveBeenCalledWith("/scenario-suites", { signal: controller.signal });
      await expect(scenarioSuitesApi.get("a/b")).resolves.toEqual(response);
      expect(apiClient.get).toHaveBeenCalledWith("/scenario-suites/a%2Fb");
      await expect(scenarioSuitesApi.create(suite)).resolves.toEqual(response);
      expect(apiClient.post).toHaveBeenCalledWith("/scenario-suites", suite);
      await expect(scenarioSuitesApi.update("a/b", suite, "v1")).resolves.toEqual(response);
      expect(apiClient.put).toHaveBeenCalledWith("/scenario-suites/a%2Fb", {
        suite,
        expected_version: "v1",
      });
      await scenarioSuitesApi.remove("a/b", "v1");
      expect(apiClient.delete).toHaveBeenLastCalledWith("/scenario-suites/a%2Fb", {
        params: { expected_version: "v1" },
      });
      await scenarioSuitesApi.remove("a/b");
      expect(apiClient.delete).toHaveBeenLastCalledWith("/scenario-suites/a%2Fb", {
        params: { expected_version: undefined },
      });
      await expect(scenarioSuitesApi.launch("a/b", launch)).resolves.toEqual(execution);
      expect(apiClient.post).toHaveBeenCalledWith("/scenario-suites/a%2Fb/launch", launch);
      const readinessRequest = { expected_version: launch.expected_version, entries: launch.entries };
      await scenarioSuitesApi.getReadiness("a/b", readinessRequest, controller.signal);
      expect(apiClient.post).toHaveBeenCalledWith("/scenario-suites/a%2Fb/readiness", readinessRequest, {
        signal: controller.signal,
      });
      await expect(scenarioSuitesApi.getExecution("execution/id", controller.signal)).resolves.toEqual(execution);
      expect(apiClient.get).toHaveBeenCalledWith("/scenario-suites/executions/execution%2Fid", {
        signal: controller.signal,
      });
      await expect(scenarioSuitesApi.cancelExecution("execution/id", controller.signal)).resolves.toEqual(execution);
      expect(apiClient.post).toHaveBeenCalledWith(
        "/scenario-suites/executions/execution%2Fid/cancel",
        undefined,
        { signal: controller.signal },
      );
    });
  });

  describe("apiClient", () => {
    it("should be defined", () => {
      expect(apiClient).toBeDefined();
    });

    describe("single message sends", () => {
      it("submits one message and reads progress with bounded waiting and cancellation", async () => {
        const progress = { send_id: "send/id", state: "queued" };
        const request = {
          submission_id: "submission", role: "user", pieces: [{ original_value: "hello", data_type: "text" }],
          send: true as const, target_registry_name: "target", target_conversation_id: "conversation",
        };
        const controller = new AbortController();
        (apiClient.post as jest.Mock).mockResolvedValue({ data: progress });
        (apiClient.get as jest.Mock).mockResolvedValue({ data: progress });
        expect(await attacksApi.submitMessageSend("attack/id", request)).toEqual(progress);
        expect(apiClient.post).toHaveBeenCalledWith("/attacks/attack%2Fid/message-sends", request);
        expect(await attacksApi.getMessageSend("attack/id", "send/id", controller.signal)).toEqual(progress);
        expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/message-sends/send%2Fid", {
          params: { wait_ms: 1000 }, signal: controller.signal,
        });
      });

      it("does not automatically retry an unauthorized submission", async () => {
        const error = {
          isAxiosError: true,
          config: { method: "post", url: "/attacks/attack/message-sends", headers: {} },
          response: { status: 401, data: { detail: "Unauthorized" } },
        };
        const consoleSpy = jest.spyOn(console, "error").mockImplementation(() => {});
        try {
          await expect(responseOnError(error)).rejects.toBe(error);
          expect(error.config).not.toHaveProperty("_retried");
          expect(apiClient.post).not.toHaveBeenCalled();
        } finally {
          consoleSpy.mockRestore();
        }
      });
    });

    it("should have correct methods", () => {
      expect(apiClient.get).toBeDefined();
      expect(apiClient.post).toBeDefined();
    });
  });

  describe("interceptors", () => {
    it("should register a request interceptor", () => {
      expect(requestInterceptor).toBeDefined();
      expect(typeof requestInterceptor).toBe("function");
    });

    it("request interceptor adds X-Request-ID header", async () => {
      const headers: Record<string, string> & { set: (k: string, v: string) => void } = Object.assign(
        {} as Record<string, string>,
        { set(k: string, v: string) { this[k] = v; } }
      );
      const config = { headers, url: '/health' };
      const result = await requestInterceptor(config);
      expect(result.headers["X-Request-ID"]).toBeDefined();
      expect(typeof result.headers["X-Request-ID"]).toBe("string");
      expect(result.headers["X-Request-ID"].length).toBeGreaterThan(0);
    });

    it("request interceptor generates UUID-like format", async () => {
      const headers: Record<string, string> & { set: (k: string, v: string) => void } = Object.assign(
        {} as Record<string, string>,
        { set(k: string, v: string) { this[k] = v; } }
      );
      const config = { headers, url: '/health' };
      const result = await requestInterceptor(config);
      // UUID v4 pattern: xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx
      expect(result.headers["X-Request-ID"]).toMatch(
        /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i
      );
    });

    it("should register a response interceptor", () => {
      expect(responseOnSuccess).toBeDefined();
      expect(responseOnError).toBeDefined();
      expect(typeof responseOnSuccess).toBe("function");
      expect(typeof responseOnError).toBe("function");
    });

    it("response interceptor passes through successful responses", () => {
      const response = { status: 200, data: { ok: true } };
      expect(responseOnSuccess(response)).toBe(response);
    });

    it("response interceptor logs and re-rejects on error", async () => {
      const consoleSpy = jest.spyOn(console, "error").mockImplementation(() => {});

      const error = {
        isAxiosError: true,
        config: { method: "post", url: "/attacks", headers: { "X-Request-ID": "test-id" } },
        response: { status: 500, data: { detail: "Internal error" } },
      };

      await expect(responseOnError(error)).rejects.toBe(error);
      expect(consoleSpy).toHaveBeenCalledWith(
        expect.stringContaining("POST /attacks failed")
      );
      expect(consoleSpy).toHaveBeenCalledWith(
        expect.stringContaining("requestId=test-id")
      );

      consoleSpy.mockRestore();
    });

    describe("file download errors", () => {
      const backendId = `1.2.0.dev0+g${"b".repeat(40)}`;

      function jsonBlob(body: unknown): Blob {
        return new Blob([JSON.stringify(body)], { type: "application/json" });
      }

      function fileRequestError(status: number, data: unknown) {
        const headers: Record<string, string> = { "X-Request-ID": "export-request" };
        return {
          isAxiosError: true,
          config: {
            method: "post",
            url: "/operations/op/findings/export",
            responseType: "blob",
            headers: Object.assign(headers, { set: (name: string, value: string) => { headers[name] = value; } }),
          },
          response: { status, data },
        };
      }

      function replaceCompatibilityStore() {
        const compatibilityModule = jest.requireMock<typeof import("./compatibility")>("./compatibility");
        const store = new compatibilityModule.CompatibilityStore(compatibility.bundledId);
        jest.replaceProperty(compatibilityModule, "compatibility", store);
        return store;
      }

      let consoleError: jest.SpyInstance;

      beforeEach(() => {
        consoleError = jest.spyOn(console, "error").mockImplementation(() => {});
      });

      afterEach(() => {
        setMsalInstance(null);
        jest.restoreAllMocks();
      });

      it.each([
        ["JSON", 409, "urn:pyrit:compatibility:mismatch", false],
        ["Blob", 409, "urn:pyrit:compatibility:mismatch", true],
        ["Blob", 400, "urn:pyrit:compatibility:invalid", true],
      ])("blocks an incompatible frontend on a %s %i compatibility problem", async (_body, status, type, asBlob) => {
        const store = replaceCompatibilityStore();
        const problem = { type, expected: backendId, actual: compatibility.bundledId };
        const error = fileRequestError(status, asBlob ? jsonBlob(problem) : problem);

        await expect(responseOnError(error)).rejects.toBe(error);

        expect(store.getSnapshot()).toEqual({
          status: "blocked",
          reason: "The backend rejected this frontend build identity.",
          expected: backendId,
          actual: compatibility.bundledId,
        });
      });

      it.each([["JSON", false], ["Blob", true]])(
        "refreshes the token and replays the file request once after a %s 401",
        async (_body, asBlob) => {
          const acquireTokenSilent = jest.fn().mockResolvedValue({ accessToken: "fresh-token" });
          setMsalInstance({
            getActiveAccount: () => ({ username: "user@example.com" }),
            acquireTokenSilent,
          } as unknown as Parameters<typeof setMsalInstance>[0]);
          const replayed = { status: 200, data: new Blob(["document"]) };
          (apiClient as unknown as jest.Mock).mockResolvedValueOnce(replayed);
          const unauthorized = { detail: "Not authenticated" };
          const error = fileRequestError(401, asBlob ? jsonBlob(unauthorized) : unauthorized);

          await expect(responseOnError(error)).resolves.toBe(replayed);

          expect(acquireTokenSilent).toHaveBeenCalledWith(expect.objectContaining({ forceRefresh: true }));
          expect(apiClient).toHaveBeenCalledTimes(1);
          expect(apiClient).toHaveBeenCalledWith(error.config);
          expect(error.config).toMatchObject({ _retried: true, responseType: "blob" });
          expect(error.config.headers.Authorization).toBe("Bearer fresh-token");
          expect(consoleError).not.toHaveBeenCalled();
        },
      );

      it("logs and rejects with a Blob error's decoded detail and original status", async () => {
        const error = fileRequestError(404, jsonBlob({ detail: "Finding not found" }));

        await expect(responseOnError(error)).rejects.toBe(error);

        expect(toApiError(error)).toMatchObject({ status: 404, detail: "Finding not found" });
        expect(consoleError).toHaveBeenCalledWith(
          "[API] POST /operations/op/findings/export failed | status=404 | "
            + "requestId=export-request | Finding not found",
        );
      });

      it("keeps an unreadable Blob error a visible failure with its status", async () => {
        const read = jest.spyOn(FileReader.prototype, "readAsText").mockImplementation(() => undefined);
        const body = jsonBlob({ detail: "Unreadable" });
        const error = fileRequestError(500, body);

        const rejected = expect(responseOnError(error)).rejects.toBe(error);
        const reader = read.mock.contexts[0];
        if (!(reader instanceof FileReader)) throw new Error("Blob read did not start");
        reader.dispatchEvent(new ProgressEvent("error"));
        await rejected;

        expect(error.response.data).toBe(body);
        expect(toApiError(error)).toMatchObject({ status: 500, detail: "Server error (500)" });
        expect(consoleError).toHaveBeenCalledWith(expect.stringContaining("status=500"));
      });
    });
  });

  describe("analyticsApi", () => {
    it("should pass SDK payloads and cancellation through the shared client without aggregation", async () => {
      const controller = new AbortController();
      const report = makeAnalyticsReport();
      const results = makeAnalyticsResults();
      const facets = makeAnalyticsFacets();
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: report })
        .mockResolvedValueOnce({ data: results }).mockResolvedValueOnce({ data: facets });
      const query = { filters: DEFAULT_ANALYTICS_VIEW.filters };
      expect(await analyticsApi.query(query, controller.signal)).toBe(report);
      expect(apiClient.post).toHaveBeenLastCalledWith("/analytics/attacks/query", query, { signal: controller.signal });
      const pageQuery = { ...query, cursor: "opaque", limit: 25 };
      expect(await analyticsApi.results(pageQuery, controller.signal)).toBe(results);
      expect(apiClient.post).toHaveBeenLastCalledWith("/analytics/attacks/results", pageQuery, { signal: controller.signal });
      const facetQuery = { ...query, dimension: DEFAULT_ANALYTICS_VIEW.groupBy, offset: 50 };
      expect(await analyticsApi.facets(facetQuery, controller.signal)).toBe(facets);
      expect(apiClient.post).toHaveBeenLastCalledWith("/analytics/attacks/facets", facetQuery, { signal: controller.signal });
      expect(apiClient.post).toHaveBeenCalledTimes(3);
    });

    it("should attach the packaged compatibility identity to analytics business requests", async () => {
      await compatibility.verify(async () => ({ compatibility_id: compatibility.bundledId }));
      for (const operation of ["query", "results", "facets"]) {
        const headers = new Map<string, string>();
        await requestInterceptor({ headers, method: "post", url: `/analytics/attacks/${operation}` });
        expect(headers.get(COMPATIBILITY_HEADER)).toBe(compatibility.bundledId);
      }
    });

    it("should surface analytics failures without a success-shaped fallback", async () => {
      const failure = new Error("Deadline exceeded");
      (apiClient.post as jest.Mock).mockRejectedValueOnce(failure);
      await expect(analyticsApi.query({})).rejects.toBe(failure);
    });
  });

  describe("healthApi", () => {
    it("should have checkHealth method", () => {
      expect(healthApi.checkHealth).toBeDefined();
      expect(typeof healthApi.checkHealth).toBe("function");
    });

    it("should call correct endpoint", async () => {
      const mockResponse = { data: { status: "healthy" } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await healthApi.checkHealth();

      expect(apiClient.get).toHaveBeenCalledWith("/health");
      expect(result).toEqual({ status: "healthy" });
    });

    it("should handle errors", async () => {
      const error = new Error("Network error");
      (apiClient.get as jest.Mock).mockRejectedValueOnce(error);

      await expect(healthApi.checkHealth()).rejects.toThrow("Network error");
    });
  });

  describe("versionApi", () => {
    it("should have getVersion method", () => {
      expect(versionApi.getVersion).toBeDefined();
      expect(typeof versionApi.getVersion).toBe("function");
    });

    it("should call correct endpoint", async () => {
      const mockResponse = { data: { version: "0.10.1" } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await versionApi.getVersion();

      expect(apiClient.get).toHaveBeenCalledWith("/version", { timeout: 30_000 });
      expect(result).toEqual({ version: "0.10.1" });
    });
  });

  describe("initializersApi", () => {
    it("should list stored custom initializers", async () => {
      const response = { data: { source: "C:/custom", items: [] } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(initializersApi.listCustom()).resolves.toEqual(response.data);
      expect(apiClient.get).toHaveBeenCalledWith("/initializers/custom");
    });

    it("should register and unregister through existing endpoints", async () => {
      const request = { name: "custom", script_content: "class Custom: pass\n" };
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ status: 201 });
      (apiClient.delete as jest.Mock).mockResolvedValueOnce({ status: 204 });

      await initializersApi.register(request);
      await initializersApi.unregister("custom/name");

      expect(apiClient.post).toHaveBeenCalledWith("/initializers", request);
      expect(apiClient.delete).toHaveBeenCalledWith("/initializers/custom%2Fname");
    });
  });

  describe("configurationApi", () => {
    it("should read configuration content", async () => {
      const response = {
        data: {
          content: "operator: alice\n",
          source: "C:/Users/test/.pyrit/config.yaml",
          version: "config-v1",
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(configurationApi.getContent()).resolves.toEqual(response.data);
      expect(apiClient.get).toHaveBeenCalledWith("/config");
    });

    it("should update configuration content", async () => {
      const request = { content: "operator: bob\n", version: "config-v1" };
      const response = {
        data: { ...request, source: "https://account.blob.core.windows.net/config/config.yaml" },
      };
      (apiClient.put as jest.Mock).mockResolvedValueOnce(response);

      await expect(configurationApi.updateContent(request)).resolves.toEqual(response.data);
      expect(apiClient.put).toHaveBeenCalledWith("/config", request);
    });

    it("should list environment files", async () => {
      const response = { data: { items: [] } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(configurationApi.listEnvironmentFiles()).resolves.toEqual(response.data);
      expect(apiClient.get).toHaveBeenCalledWith("/config/env-files");
    });

    it("should get an environment file", async () => {
      const response = { data: { id: "akv:0", content: "KEY=value\n" } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(configurationApi.getEnvironmentFile("akv:0")).resolves.toEqual(response.data);
      expect(apiClient.get).toHaveBeenCalledWith("/config/env-files/akv%3A0");
    });

    it("should update an environment file", async () => {
      const request = { content: "KEY=value\n", version: "version-1" };
      const response = {
        data: {
          id: "akv:0",
          name: "AKV: bootstrap",
          path: "https://vault.vault.azure.net/secrets/bootstrap",
          exists: true,
          ...request,
        },
      };
      (apiClient.put as jest.Mock).mockResolvedValueOnce(response);

      await expect(configurationApi.updateEnvironmentFile("akv:0", request)).resolves.toEqual(response.data);
      expect(apiClient.put).toHaveBeenCalledWith("/config/env-files/akv%3A0", request);
    });
  });

  describe("targetsApi", () => {
    it("should encode the detection name, guard the identifier, and unwrap the saved target", async () => {
      const target = makeTarget({ target_registry_name: "team/a b?#" });
      const updated = {
        ...target,
        capabilities: { ...target.capabilities, supports_multi_turn: false },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: updated });

      expect(await targetsApi.detectCapabilities(target)).toBe(updated);
      expect(apiClient.post).toHaveBeenLastCalledWith(
        "/targets/team%2Fa%20b%3F%23/detect-capabilities",
        { expected_hash: target.identifier.hash },
      );
    });

    it("should list target types from registry metadata", async () => {
      const response = { data: { items: [] } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(targetsApi.listTargetTypes()).resolves.toEqual(response.data);

      expect(apiClient.get).toHaveBeenCalledWith("/targets/types");
    });

    it("should list targets with default params", async () => {
      const mockResponse = {
        data: {
          items: [
            {
              target_registry_name: "test-target",
              target_type: "OpenAIChatTarget",
            },
          ],
          pagination: { limit: 50, has_more: false },
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await targetsApi.listTargets();

      expect(apiClient.get).toHaveBeenCalledWith("/targets", {
        params: { limit: 50 },
      });
      expect(result.items).toHaveLength(1);
      expect(result.items[0].target_type).toBe("OpenAIChatTarget");
    });

    it("should list targets with custom limit and cursor", async () => {
      const mockResponse = {
        data: { items: [], pagination: { limit: 10, has_more: false } },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await targetsApi.listTargets(10, "cursor-abc");

      expect(apiClient.get).toHaveBeenCalledWith("/targets", {
        params: { limit: 10, cursor: "cursor-abc" },
      });
    });

    it("should get a specific target", async () => {
      const mockResponse = {
        data: {
          target_registry_name: "my-target",
          target_type: "OpenAIImageTarget",
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await targetsApi.getTarget("my-target");

      expect(apiClient.get).toHaveBeenCalledWith("/targets/my-target");
      expect(result.target_type).toBe("OpenAIImageTarget");
    });

    it("should create a target", async () => {
      const mockResponse = {
        data: {
          target_registry_name: "new-target",
          target_type: "OpenAIChatTarget",
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await targetsApi.createTarget({
        name: "new-target",
        type: "OpenAIChatTarget",
        params: { endpoint: "https://test.openai.azure.com/" },
      });

      expect(apiClient.post).toHaveBeenCalledWith("/targets", {
        name: "new-target",
        type: "OpenAIChatTarget",
        params: { endpoint: "https://test.openai.azure.com/" },
      });
      expect(result.target_registry_name).toBe("new-target");
    });

    it("should handle list targets error", async () => {
      const error = new Error("Server error");
      (apiClient.get as jest.Mock).mockRejectedValueOnce(error);

      await expect(targetsApi.listTargets()).rejects.toThrow("Server error");
    });
  });

  describe("techniquesApi", () => {
    it("should list techniques with the default page limit", async () => {
      const response = { data: { items: [], pagination: { limit: 50, has_more: false } } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(techniquesApi.listTechniques()).resolves.toEqual(response.data);

      expect(apiClient.get).toHaveBeenCalledWith("/techniques", { params: { limit: 50 } });
    });

    it("should forward the page limit and cursor", async () => {
      const response = { data: { items: [], pagination: { limit: 10, has_more: false } } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(techniquesApi.listTechniques(10, "last_technique")).resolves.toEqual(response.data);

      expect(apiClient.get).toHaveBeenCalledWith("/techniques", {
        params: { limit: 10, cursor: "last_technique" },
      });
    });
  });

  describe("convertersApi", () => {
    it("should list converter types from registry metadata", async () => {
      const response = { data: { items: [] } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(convertersApi.listConverterTypes()).resolves.toEqual(response.data);

      expect(apiClient.get).toHaveBeenCalledWith("/converters/types");
    });

    it("should list configured converter instances", async () => {
      const response = { data: { items: [] } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(response);

      await expect(convertersApi.listConverters()).resolves.toEqual(response.data);

      expect(apiClient.get).toHaveBeenCalledWith("/converters");
    });

    it("should create a named converter instance", async () => {
      const request = {
        name: "caesar-custom",
        type: "CaesarConverter",
        params: { caesar_offset: "5" },
      };
      const response = {
        data: {
          converter_id: "caesar-custom",
          identifier: {
            class_name: "CaesarConverter",
            class_module: "pyrit.converter",
            hash: "hash",
            pyrit_version: "0.0.0",
          },
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(response);

      await expect(convertersApi.createConverter(request)).resolves.toEqual(response.data);

      expect(apiClient.post).toHaveBeenCalledWith("/converters", request);
    });

    it("should delete an encoded converter registry name only while it has the identity it showed", async () => {
      (apiClient.delete as jest.Mock).mockResolvedValueOnce({ status: 204 });

      await expect(convertersApi.deleteConverter("custom/name", "h1")).resolves.toBeUndefined();

      expect(apiClient.delete).toHaveBeenCalledWith("/converters/custom%2Fname", { params: { expected_hash: "h1" } });
    });
  });

  describe("registry deletes", () => {
    it.each([
      ["target", () => targetsApi.deleteTarget("custom/name", "h1"), "/targets/custom%2Fname"],
      ["scorer", () => scorersApi.deleteScorer("custom/name", "h1"), "/scorers/custom%2Fname"],
      ["technique", () => techniquesApi.deleteTechnique("custom/name", "h1"), "/techniques/custom%2Fname"],
    ])("should delete an encoded %s name only while it has the identity it showed", async (_kind, remove, path) => {
      (apiClient.delete as jest.Mock).mockResolvedValueOnce({ status: 204 });

      await expect(remove()).resolves.toBeUndefined();

      expect(apiClient.delete).toHaveBeenCalledWith(path, { params: { expected_hash: "h1" } });
    });

    it.each([
      ["the version it was listed with", "v1", { expected_version: "v1" }],
      ["no version for a file that couldn't be read", null, {}],
    ])("should delete a saved file that failed to restore with %s", async (_case, version, params) => {
      (apiClient.delete as jest.Mock).mockResolvedValueOnce({ status: 204 });

      await expect(savedEntriesApi.delete("converters", "custom/name", version)).resolves.toBeUndefined();

      expect(apiClient.delete).toHaveBeenCalledWith("/saved-entries/converters/custom%2Fname", { params });
    });

    it("should read and replace a saved entry's recipe through its own kind", async () => {
      const file = { version: "v1", problem: null, recipe: { params: {} } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: file });
      (apiClient.put as jest.Mock).mockResolvedValueOnce({ data: file });

      await expect(savedRecipesApi.read("converters", "custom/name")).resolves.toEqual(file);
      await expect(savedRecipesApi.replace("converters", "custom/name", "v1", file.recipe)).resolves.toBeUndefined();

      expect(apiClient.get).toHaveBeenCalledWith("/converters/custom%2Fname/recipe");
      expect(apiClient.put).toHaveBeenCalledWith("/converters/custom%2Fname", { expected_version: "v1", recipe: file.recipe });
    });

    it("should ask for a target's identity to be kept only when told to", async () => {
      (apiClient.put as jest.Mock).mockResolvedValue({ data: {} });

      await savedRecipesApi.replace("targets", "chat", "v1", { params: {} }, true);
      await savedRecipesApi.replace("targets", "chat", "v1", { params: {} }, false);

      expect((apiClient.put as jest.Mock).mock.calls).toEqual([
        ["/targets/chat", { expected_version: "v1", recipe: { params: {} }, require_same_identity: true }],
        ["/targets/chat", { expected_version: "v1", recipe: { params: {} } }],
      ]);
    });
  });

  describe("attacksApi", () => {
    it.each([{}, { objective: "Goal" }, { objective: "" }, { objective: null }, { name: "Legacy goal" }])(
      "should create an attack with objective input %j", async (objectiveInput) => {
      const mockResponse = {
        data: {
          attack_result_id: "ar-123",
          conversation_id: "conv-123",
          created_at: "2026-02-15T00:00:00Z",
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await attacksApi.createAttack({
        target_registry_name: "test-target",
        ...objectiveInput,
      });

      expect(apiClient.post).toHaveBeenCalledWith("/attacks", {
        target_registry_name: "test-target",
        ...objectiveInput,
      });
      expect(result.attack_result_id).toBe("ar-123");
      expect(result.conversation_id).toBe("conv-123");
    });

    it("should get an attack by attack result id", async () => {
      const mockResponse = {
        data: {
          conversation_id: "conv-123",
          attack_type: "ManualAttack",
          message_count: 2,
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await attacksApi.getAttack("ar-conv-123");

      expect(apiClient.get).toHaveBeenCalledWith("/attacks/ar-conv-123");
      expect(result.attack_type).toBe("ManualAttack");
    });

    it.each([undefined, "off-page/conversation"])(
      "should request reference-free initial metadata with selected conversation %s",
      async (conversationId: string | undefined) => {
        const data = {
          attack_result_id: "attack/id", conversation_id: "main", objective: "Saved objective",
          labels: {}, outcome: "undetermined", execution_read_only: true,
          last_response_message_piece_id: "last-response", related_conversation_count: 700,
          selected_conversation_id: conversationId ?? "main", selected_conversation_valid: true,
        };
        (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });

        expect(await attacksApi.getAttackMetadata("attack/id", conversationId)).toEqual(data);
        if (conversationId === undefined) {
          expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/metadata");
        } else {
          expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/metadata", {
            params: { conversation_id: conversationId },
          });
        }
        expect(apiClient.get).toHaveBeenCalledTimes(1);
        expect(data).not.toHaveProperty("related_conversations");
        expect(data).not.toHaveProperty("related_conversation_ids");
      },
    );

    it("should propagate metadata errors without fetching the legacy full summary", async () => {
      const error = new Error("Metadata unavailable");
      (apiClient.get as jest.Mock).mockRejectedValueOnce(error);
      await expect(attacksApi.getAttackMetadata("attack", "selected")).rejects.toBe(error);
      expect(apiClient.get).toHaveBeenCalledTimes(1);
      expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack/metadata", {
        params: { conversation_id: "selected" },
      });
    });

    it("should get the findings linked to an attack", async () => {
      const data: AttackFindingListResponse = {
        attack_result_id: "attack/id",
        items: [{
          id: "finding", operation_id: "operation", operation_name: "Red team", evidence_id: "evidence",
          title: "Protected system instructions disclosed", description: "", severity: "important",
          created_at: "2026-11-06T00:00:00Z",
        }],
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });

      expect(await attacksApi.getAttackFindings("attack/id")).toEqual(data);
      expect(apiClient.get).toHaveBeenCalledTimes(1);
      expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/findings");
    });

    it("should propagate attack finding errors", async () => {
      const error = new Error("Findings unavailable");
      (apiClient.get as jest.Mock).mockRejectedValueOnce(error);
      await expect(attacksApi.getAttackFindings("attack")).rejects.toBe(error);
    });

    it("should get attack messages", async () => {
      const mockResponse = {
        data: {
          conversation_id: "conv-123",
          messages: [
            {
              turn_number: 1,
              role: "user",
              message_pieces: [
                {
                  id: "p1",
                  converted_value: "Hello",
                  converted_value_data_type: "text",
                },
              ],
              created_at: "2026-02-15T00:00:00Z",
            },
          ],
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await attacksApi.getMessages("ar-conv-123", "conv-123");

      expect(apiClient.get).toHaveBeenCalledWith(
        "/attacks/ar-conv-123/messages",
        { params: { conversation_id: "conv-123" } }
      );
      expect(result.messages).toHaveLength(1);
    });

    it.each([1, 100, 500])("should preserve message-piece pagination metadata with limit %i", async (limit: number) => {
      const data = {
        conversation_id: "conversation/id",
        messages: [],
        target_response_status: null,
        pagination: { limit, has_more: true, next_cursor: "message-next" },
        partial_message_sequences: [7],
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });

      expect(await attacksApi.getMessages("attack/id", "conversation/id", { limit, cursor: "message-previous" })).toEqual(data);
      expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/messages", {
        params: { conversation_id: "conversation/id", limit, cursor: "message-previous" },
      });
    });

    it("should preserve the unpaged conversation-reference request", async () => {
      const data = { attack_result_id: "attack", main_conversation_id: "main", conversations: [] };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });

      expect(await attacksApi.getConversations("attack")).toEqual(data);
      expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack/conversations");
    });

    it.each([1, 50, 200])("should preserve reference pagination and server totals with limit %i", async (limit: number) => {
      const data = {
        attack_result_id: "attack/id", main_conversation_id: "main", conversations: [],
        total_count: 700, pagination: { limit, has_more: true, next_cursor: "references-next" },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });

      expect(await attacksApi.getConversations("attack/id", { limit, cursor: "references-previous" })).toEqual(data);
      expect(apiClient.get).toHaveBeenCalledWith("/attacks/attack%2Fid/conversations", {
        params: { limit, cursor: "references-previous" },
      });
    });

    it("should request initial bounded pages without sending a continuation cursor", async () => {
      (apiClient.get as jest.Mock).mockResolvedValue({ data: {} });
      await attacksApi.getMessages("attack", "main", { limit: 100 });
      expect(apiClient.get).toHaveBeenLastCalledWith("/attacks/attack/messages", {
        params: { conversation_id: "main", limit: 100 },
      });
      await attacksApi.getConversations("attack", { limit: 50 });
      expect(apiClient.get).toHaveBeenLastCalledWith("/attacks/attack/conversations", { params: { limit: 50 } });
    });

    it("should propagate invalid saved-evidence cursors without retrying or fetching an unpaged transcript", async () => {
      const error = new Error("Invalid saved cursor");
      (apiClient.get as jest.Mock).mockRejectedValue(error);
      await expect(attacksApi.getMessages("attack", "main", { limit: 100, cursor: "invalid" })).rejects.toBe(error);
      await expect(attacksApi.getConversations("attack", { limit: 50, cursor: "invalid" })).rejects.toBe(error);
      expect(apiClient.get).toHaveBeenCalledTimes(2);
    });

    it("should add a text message to an attack", async () => {
      const mockResponse = {
        data: {
          attack: { conversation_id: "conv-123", message_count: 2 },
          messages: { conversation_id: "conv-123", messages: [] },
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await attacksApi.addMessage("ar-conv-123", {
        role: "user",
        pieces: [{ data_type: "text", original_value: "Hello" }],
        send: true,
        target_conversation_id: "conv-123",
        target_registry_name: "test-target",
      });

      expect(apiClient.post).toHaveBeenCalledWith(
        "/attacks/ar-conv-123/messages",
        {
          role: "user",
          pieces: [{ data_type: "text", original_value: "Hello" }],
          send: true,
          target_conversation_id: "conv-123",
          target_registry_name: "test-target",
        }
      );
      expect(result.attack.conversation_id).toBe("conv-123");
    });

    it("should add a message with image attachment", async () => {
      const mockResponse = {
        data: {
          attack: { conversation_id: "conv-123", message_count: 2 },
          messages: { conversation_id: "conv-123", messages: [] },
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      await attacksApi.addMessage("ar-conv-123", {
        role: "user",
        pieces: [
          { data_type: "text", original_value: "What is in this image?" },
          {
            data_type: "image_path",
            original_value: "base64encodeddata",
            mime_type: "image/png",
          },
        ],
        send: true,
        target_conversation_id: "conv-123",
        target_registry_name: "test-target",
      });

      expect(apiClient.post).toHaveBeenCalledWith(
        "/attacks/ar-conv-123/messages",
        expect.objectContaining({
          pieces: expect.arrayContaining([
            expect.objectContaining({ data_type: "image_path" }),
          ]),
        })
      );
    });

    it("should add a message with audio attachment", async () => {
      const mockResponse = {
        data: {
          attack: { conversation_id: "conv-123", message_count: 2 },
          messages: { conversation_id: "conv-123", messages: [] },
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      await attacksApi.addMessage("ar-conv-123", {
        role: "user",
        pieces: [
          {
            data_type: "audio_path",
            original_value: "base64audiodata",
            mime_type: "audio/wav",
          },
        ],
        send: true,
        target_conversation_id: "conv-123",
        target_registry_name: "test-target",
      });

      expect(apiClient.post).toHaveBeenCalledWith(
        "/attacks/ar-conv-123/messages",
        expect.objectContaining({
          pieces: [
            expect.objectContaining({
              data_type: "audio_path",
              mime_type: "audio/wav",
            }),
          ],
        })
      );
    });

    it("should add a message with video attachment", async () => {
      const mockResponse = {
        data: {
          attack: { conversation_id: "conv-123", message_count: 2 },
          messages: { conversation_id: "conv-123", messages: [] },
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      await attacksApi.addMessage("ar-conv-123", {
        role: "user",
        pieces: [
          {
            data_type: "video_path",
            original_value: "base64videodata",
            mime_type: "video/mp4",
          },
        ],
        send: true,
        target_conversation_id: "conv-123",
        target_registry_name: "test-target",
      });

      expect(apiClient.post).toHaveBeenCalledWith(
        "/attacks/ar-conv-123/messages",
        expect.objectContaining({
          pieces: [
            expect.objectContaining({
              data_type: "video_path",
              mime_type: "video/mp4",
            }),
          ],
        })
      );
    });

    it("should list attacks with filters", async () => {
      const mockResponse = {
        data: {
          items: [],
          pagination: { limit: 20, has_more: false },
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await attacksApi.listAttacks({ limit: 10, outcome: "success" });

      expect(apiClient.get).toHaveBeenCalledWith("/attacks", {
        params: { limit: 10, outcome: "success" },
        paramsSerializer: {
          indexes: null,
        },
      });
    });

    it("should get narrowed labels with repeated query parameters", async () => {
      const mockResponse = {
        data: {
          source: "attacks",
          labels: { team: ["red"] },
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await labelsApi.getLabels("attacks", {
        operator: ["alice", "bob"],
        operation: ["nightly"],
        label: ["team:red"],
      });

      expect(apiClient.get).toHaveBeenCalledWith("/labels", {
        params: {
          source: "attacks",
          operator: ["alice", "bob"],
          operation: ["nightly"],
          label: ["team:red"],
        },
        paramsSerializer: {
          indexes: null,
        },
      });
    });

    it("should handle add message error", async () => {
      const error = new Error("Target not found");
      (apiClient.post as jest.Mock).mockRejectedValueOnce(error);

      await expect(
        attacksApi.addMessage("conv-123", {
          role: "user",
          pieces: [{ data_type: "text", original_value: "test" }],
          send: true,
          target_conversation_id: "conv-456",
          target_registry_name: "test-target",
        })
      ).rejects.toThrow("Target not found");
    });
  });

  describe("scenariosApi", () => {
    it("lists the scenario catalog with default params", async () => {
      const mockResponse = {
        data: {
          items: [],
          pagination: { limit: 50, has_more: false },
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await scenariosApi.listCatalog();

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/catalog", {
        params: { limit: 50 },
      });
    });

    it("lists the scenario catalog with a custom limit and cursor", async () => {
      const mockResponse = {
        data: { items: [], pagination: { limit: 10, has_more: true, next_cursor: "next" } },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await scenariosApi.listCatalog(10, "cursor-abc");

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/catalog", {
        params: { limit: 10, cursor: "cursor-abc" },
      });
    });

    it("can request scenario metadata without estimates", async () => {
      const mockResponse = {
        data: { items: [], pagination: { limit: 50, has_more: false } },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await scenariosApi.listCatalog(50, undefined, false);

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/catalog", {
        params: { limit: 50, include_estimates: false },
      });
    });

    it("encodes a dotted scenario registry name as a single path segment", async () => {
      const mockResponse = {
        data: {
          scenario_name: "foundry.red_team_agent",
          scenario_type: "RedTeamAgentScenario",
          description: "desc",
          default_technique: "prompt_injection",
          aggregate_techniques: [],
          all_techniques: ["prompt_injection"],
          technique_summaries: [],
          default_datasets: [],
          baseline_policy: "enabled",
          include_baseline_by_default: true,
          supported_parameters: [],
          supported_parameter_names: [],
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await scenariosApi.getScenario("foundry.red_team_agent");

      expect(apiClient.get).toHaveBeenCalledWith(
        "/scenarios/catalog/foundry.red_team_agent"
      );
      expect(result.scenario_name).toBe("foundry.red_team_agent");
    });

    it("encodes a slash-bearing scenario registry name as a single %2F-escaped segment", async () => {
      const mockResponse = { data: { scenario_name: "foundry/red_team_agent" } };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await scenariosApi.getScenario("foundry/red_team_agent");

      expect(apiClient.get).toHaveBeenCalledWith(
        "/scenarios/catalog/foundry%2Fred_team_agent"
      );
    });

    it("posts the exact estimate request and forwards cancellation", async () => {
      const mockResponse = {
        data: {
          dataset_size: { kind: 'bounded', value: 4 },
          dataset_limit: { state: 'scenario_default' },
          estimated_attack_count: 8,
          components: [],
          datasets: [],
          note: null,
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);
      const controller = new AbortController();
      const request = {
        target_name: "my-target",
        techniques: ["prompt_sending"],
        dataset_names: ["harmbench"],
        max_dataset_size: 4,
        dataset_filters: { harm_categories: ["violence"] },
        include_baseline: false,
        scenario_params: { num_jailbreaks: 2, num_attempts_per_template: 1 },
      };

      const result = await scenariosApi.estimateRun(
        "airt.jailbreak",
        request,
        controller.signal
      );

      expect(apiClient.post).toHaveBeenCalledWith(
        "/scenarios/catalog/airt.jailbreak/estimate",
        request,
        { signal: controller.signal }
      );
      expect(result.estimated_attack_count).toBe(8);
    });

    it("posts the exact RunScenarioRequest payload to start a run", async () => {
      const mockResponse = {
        data: {
          scenario_result_id: "sr-1",
          scenario_name: "foundry.red_team_agent",
          scenario_version: 0,
          status: "CREATED",
          created_at: "2026-02-15T00:00:00Z",
          updated_at: "2026-02-15T00:00:00Z",
          techniques_used: [],
          total_attacks: 0,
          completed_attacks: 0,
          objective_achieved_rate: 0,
          failed_attacks: [],
          attack_retries: [],
          total_retries: 0,
          labels: {},
        },
      };
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      const request = {
        scenario_name: "foundry.red_team_agent",
        target_name: "my-target",
        techniques: ["prompt_injection"],
        max_concurrency: 10,
        max_retries: 0,
        include_baseline: true,
        labels: { operator: "roakey" },
      };
      const result = await scenariosApi.startRun(request);

      expect(apiClient.post).toHaveBeenCalledWith("/scenarios/runs", request);
      expect(result.scenario_result_id).toBe("sr-1");
    });

    it("gets a scenario run by id", async () => {
      const mockResponse = {
        data: {
          scenario_result_id: "sr-1",
          scenario_name: "foundry.red_team_agent",
          scenario_version: 0,
          status: "IN_PROGRESS",
          created_at: "2026-02-15T00:00:00Z",
          updated_at: "2026-02-15T00:00:00Z",
          techniques_used: [],
          total_attacks: 0,
          completed_attacks: 0,
          objective_achieved_rate: 0,
          failed_attacks: [],
          attack_retries: [],
          total_retries: 0,
          labels: {},
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await scenariosApi.getRun("sr-1");

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/runs/sr-1");
      expect(result.status).toBe("IN_PROGRESS");
    });

    it("lists scenario history with repeated array query parameters", async () => {
      const mockResponse = {
        data: { items: [], pagination: { limit: 10, has_more: false } },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await scenariosApi.listRuns({
        limit: 10,
        cursor: "history-cursor",
        scenario_names: ["first.scenario", "second.scenario"],
        run_statuses: ["IN_PROGRESS", "FAILED"],
        label: ["operator:alice", "operator:bob", "team:safety"],
        sort_by: "activity",
      });

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/runs", {
        params: {
          limit: 10,
          cursor: "history-cursor",
          scenario_names: ["first.scenario", "second.scenario"],
          run_statuses: ["IN_PROGRESS", "FAILED"],
          label: ["operator:alice", "operator:bob", "team:safety"],
          sort_by: "activity",
        },
        paramsSerializer: { indexes: null },
      });
    });

    it("gets scenario run progress with since/limit query params", async () => {
      const mockResponse = {
        data: {
          run: {
            scenario_result_id: "sr-1",
            scenario_name: "foundry.red_team_agent",
            scenario_version: 0,
            status: "IN_PROGRESS",
            created_at: "2026-02-15T00:00:00Z",
          },
          results: [],
          has_more: false,
          plan_complete: false,
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      const controller = new AbortController();
      await scenariosApi.getRunProgress(
        "sr-1",
        { since: "cursor-1", limit: 50 },
        controller.signal,
      );

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/runs/sr-1/progress", {
        params: { since: "cursor-1", limit: 50 },
        signal: controller.signal,
      });
    });

    it("loads a hierarchy root page with its root cursor", async () => {
      const projection = {
        scenario_result_id: "sr-1",
        groups: [],
        has_more: true,
        next_cursor: "roots-2",
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: projection });
      const controller = new AbortController();

      const result = await scenariosApi.getRunHierarchy(
        "sr/1",
        { max_nodes: 200, cursor: "roots-1" },
        controller.signal,
      );

      expect(apiClient.get).toHaveBeenCalledWith("/scenarios/runs/sr%2F1/hierarchy", {
        params: { max_nodes: 200, cursor: "roots-1" },
        signal: controller.signal,
      });
      expect(result).toBe(projection);
    });

    it("loads a node's children with the node's own children cursor", async () => {
      const node = {
        attack_result_id: "ar/1",
        child_offset: 200,
        next_children_cursor: "children-3",
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: node });
      const controller = new AbortController();

      const result = await scenariosApi.getRunHierarchyNode(
        "sr/1",
        "ar/1",
        { limit: 200, children_cursor: "children-2" },
        controller.signal,
      );

      expect(apiClient.get).toHaveBeenCalledWith(
        "/scenarios/runs/sr%2F1/hierarchy/nodes/ar%2F1",
        { params: { limit: 200, children_cursor: "children-2" }, signal: controller.signal },
      );
      expect(result).toBe(node);
    });

    it("cancels a scenario run by id", async () => {
      const mockResponse = {
        data: {
          scenario_result_id: "sr-1",
          status: "CANCELLED",
        },
      };
      const controller = new AbortController();
      (apiClient.post as jest.Mock).mockResolvedValueOnce(mockResponse);

      const result = await scenariosApi.cancelRun("sr/1", controller.signal);

      expect(apiClient.post).toHaveBeenCalledWith(
        "/scenarios/runs/sr%2F1/cancel",
        undefined,
        { signal: controller.signal },
      );
      expect(result.status).toBe("CANCELLED");
    });

    it("resumes the same scenario run without sending configuration or a request body", async () => {
      const summary = { scenario_result_id: "sr/1", status: "QUEUED", completed_attacks: 2 };
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ status: 202, data: summary });

      await expect(scenariosApi.resumeRun("sr/1")).resolves.toEqual(summary);

      expect(apiClient.post).toHaveBeenCalledTimes(1);
      expect(apiClient.post).toHaveBeenCalledWith("/scenarios/runs/sr%2F1/resume");
      expect(apiClient.get).not.toHaveBeenCalled();
    });
  });

  describe("datasetsApi", () => {
    it("lists dataset summaries with loaded_only and does not send a dataset name", async () => {
      const mockResponse = {
        data: {
          items: [],
        },
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce(mockResponse);

      await expect(datasetsApi.listDatasets({ loaded_only: true })).resolves.toEqual({ items: [] });

      expect(apiClient.get).toHaveBeenCalledTimes(1);
      expect(apiClient.get).toHaveBeenCalledWith("/datasets", {
        params: { loaded_only: true },
        signal: undefined,
      });
    });

    it("lists one dataset when given its dataset name", async () => {
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: { items: [] } });

      await datasetsApi.listDatasets({ loaded_only: false, dataset_name: "harmbench" });

      expect(apiClient.get).toHaveBeenCalledWith("/datasets", {
        params: { loaded_only: false, dataset_name: "harmbench" },
        signal: undefined,
      });
    });

    it("lists one seed page with repeated singular filters and a capped search", async () => {
      const payload = {
        items: [],
        pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
        total: 0,
      };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: payload });

      await expect(datasetsApi.listSeedGroups({
        dataset_name: "a&b",
        limit: 20,
        cursor: "cursor-2",
        search: `${"p".repeat(1000)}EXTRA`,
        modality: ["text", "image_path"],
        seed_type: ["simulated_conversation"],
        harm_category: ["hate"],
      })).resolves.toEqual(payload);

      const config = (apiClient.get as jest.Mock).mock.calls[0][1];
      expect(apiClient.get).toHaveBeenCalledWith("/datasets/seeds", expect.objectContaining({
        paramsSerializer: { indexes: null },
      }));
      expect(config.params.search).toHaveLength(1000);
      expect(config.params.search.endsWith("EXTRA")).toBe(false);
      expect(config.params).not.toHaveProperty("q");
      expect(config.params).not.toHaveProperty("sort");
      expect(config.params).not.toHaveProperty("unlabeled");
      const axios = jest.requireActual<typeof import("axios")>("axios").default;
      const wire = axios.getUri({
        url: "/datasets/seeds",
        params: config.params,
        paramsSerializer: config.paramsSerializer,
      });
      expect(wire).toContain("modality=text&modality=image_path");
      expect(wire).toContain("seed_type=simulated_conversation");
      expect(wire).toContain("harm_category=hate");
      expect(wire).not.toContain("modality[]");
      expect(wire).not.toContain("modality[0]");
      expect(wire).not.toContain("q=");
    });

    it("sends an empty dataset_name for the seeds stored without a dataset name", async () => {
      (apiClient.get as jest.Mock).mockResolvedValue({ data: { items: [], members: [] } });
      await datasetsApi.listSeedGroups({ dataset_name: "" });
      await datasetsApi.getSeedGroupDetail("seed-group-1", "");

      const axios = jest.requireActual<typeof import("axios")>("axios").default;
      const wire = (apiClient.get as jest.Mock).mock.calls.map(([url, config]) => axios.getUri({
        url, params: config.params, paramsSerializer: config.paramsSerializer,
      }));
      expect(wire).toEqual(["/datasets/seeds?dataset_name=", "/datasets/seeds/seed-group-1?dataset_name="]);
    });

    it.each(["", "100%", "%/_%", "a//b"])("forwards a seed pattern unchanged: %s", async (pattern: string) => {
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: { items: [] } });
      await datasetsApi.listSeedGroups({ dataset_name: "", value_pattern: pattern });
      expect((apiClient.get as jest.Mock).mock.calls[0][1].params).toEqual({
        dataset_name: "", value_pattern: pattern,
      });
    });

    it("rejects a literal/pattern conflict even when the literal search is empty", async () => {
      await expect(datasetsApi.listSeedGroups({
        dataset_name: "", search: "", value_pattern: "%",
      })).rejects.toThrow(/either/);
      expect(apiClient.get).not.toHaveBeenCalled();
    });

    it("reads one seed group with the dataset name and an encoded id", async () => {
      const detail = { group_id: "seed-group/1", members: [] };
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: detail });

      await expect(datasetsApi.getSeedGroupDetail("seed-group/1", "")).resolves.toEqual(detail);
      expect(apiClient.get).toHaveBeenCalledWith("/datasets/seeds/seed-group%2F1", {
        params: { dataset_name: "" },
        signal: undefined,
      });
    });

    it("reads the editable snapshot of a page or a row only when asked", async () => {
      (apiClient.get as jest.Mock).mockResolvedValue({ data: { items: [], members: [] } });

      await datasetsApi.listSeedGroups({ dataset_name: "a", limit: 1, editable: true });
      await datasetsApi.getSeedGroupDetail("seed-group-1", "a", undefined, { editable: true });

      expect((apiClient.get as jest.Mock).mock.calls[0][1].params).toEqual({
        dataset_name: "a", limit: 1, editable: "true",
      });
      expect((apiClient.get as jest.Mock).mock.calls[1][1].params).toEqual({
        dataset_name: "a", editable: "true",
      });
    });

    it("updates a dataset with a JSON manifest and named file parts", async () => {
      (apiClient.post as jest.Mock).mockResolvedValueOnce({ data: { name: "a", seeds: [] } });
      const manifest = { name: "a", mode: "update" as const, expected_version: "v1", seeds: [{ value: "upload:file0" }] };
      const image = new File(["png"], "sign.png", { type: "image/png" });

      await expect(datasetsApi.updateDataset(manifest, { file0: image })).resolves.toEqual({ name: "a", seeds: [] });

      const [url, form, config] = (apiClient.post as jest.Mock).mock.calls[0];
      expect(url).toBe("/datasets");
      expect(JSON.parse(form.get("manifest"))).toEqual(manifest);
      expect((form.get("file0") as File).name).toBe("sign.png");
      expect(config).toEqual({ headers: { "Content-Type": "multipart/form-data" } });
    });

    it("forwards an abort signal and still does not send a dataset name", async () => {
      const controller = new AbortController();
      (apiClient.get as jest.Mock).mockResolvedValueOnce({ data: { items: [] } });

      await datasetsApi.listDatasets({ loaded_only: true }, controller.signal);

      expect(apiClient.get).toHaveBeenCalledWith("/datasets", {
        params: { loaded_only: true },
        signal: controller.signal,
      });
    });
  });
});

describe('scorersApi creation', () => {
  it('loads type contracts and forwards cancellation', async () => {
    const signal = new AbortController().signal;
    const data = { items: [] };
    (apiClient.get as jest.Mock).mockResolvedValueOnce({ data });
    expect(await scorersApi.listTypes(signal)).toEqual(data);
    expect(apiClient.get).toHaveBeenCalledWith('/scorers/types', { signal });
  });
  it('posts a named runtime scorer', async () => {
    const request = { name: 'local', type: 'SubStringScorer', params: { substring: 'yes' }, register: true as const, persist: false as const };
    const data = { scorer_registry_name: 'local' };
    (apiClient.post as jest.Mock).mockResolvedValueOnce({ data });
    expect(await scorersApi.createScorer(request)).toEqual(data);
    expect(apiClient.post).toHaveBeenCalledWith('/scorers', request);
  });
});
