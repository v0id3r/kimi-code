import { mkdir, mkdtemp, readFile, realpath, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { RequestError, type NewSessionResponse, type RequestPermissionRequest } from '@agentclientprotocol/sdk';
import { CoreLoopEvent, getLiveSessionById, IAgentLifecycleService, IEventBus, type Interaction } from '@moonshot-ai/agent-core-v2';
import { ToolUpdated } from '@moonshot-ai/agent-core-v2/agent/toolExecutor/toolExecutorEvents';
import {
  askUserQuestion,
  call,
  createFakeModel,
  exitPlanMode,
  FAKE_PROVIDER_DEFAULTS,
  fakeModelConfig,
  held,
  reply,
  batch,
  withUsage,
  type UsageSpec,
  say,
  write,
  type FakeModel,
} from '@moonshot-ai/testkit/model';
import { removeDirectory, slashPathOf, writeKimiConfig, type KimiConfig } from '@moonshot-ai/testkit/fixtures';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AcpInteractionBridge } from '../src/interaction-bridge';
import { AcpSession, mapPromptLaunchError } from '../src/session';
import { IAgentLoopService } from '@moonshot-ai/agent-core-v2/agent/loop/loop';
import type { PromptOrigin } from '@moonshot-ai/agent-core-v2/agent/contextMemory/types';
import { createUserMessage } from '@moonshot-ai/core/llm/message';
import { createTestClient, type TestClient } from './_helpers/acpClient';
import { solidPngBase64 } from './_helpers/png';

describe('acp-server real prompt turn (scripted LLM)', () => {
  let homeDir: string | undefined;
  let client: TestClient | undefined;
  let model: FakeModel | undefined;

  afterEach(async () => {
    vi.restoreAllMocks();
    if (client !== undefined) {
      await client.close();
      client = undefined;
    }
    if (model !== undefined) {
      const current = model;
      model = undefined;
      try {
        current.verify();
      } finally {
        await current.close();
      }
    }
    if (homeDir !== undefined) {
      await removeDirectory(homeDir);
      homeDir = undefined;
    }
  });

  function installTerminalClient(c: TestClient): void {
    c.onRequest('terminal/create', () => ({ terminalId: 'term-1' }));
    c.onRequest('terminal/output', () => ({
      output: 'hello_from_bash\ndelta_stream\n',
      truncated: false,
      exitStatus: { exitCode: 0, signal: null },
    }));
    c.onRequest('terminal/wait_for_exit', () => ({ exitCode: 0, signal: null }));
    c.onRequest('terminal/kill', () => ({}));
    c.onRequest('terminal/release', () => ({}));
  }

  async function boot(
    clientCapabilities: Record<string, unknown> = {},
    imageInput = false,
    defaults?: Pick<KimiConfig, 'defaultPlanMode' | 'defaultPermissionMode' | 'extra'>,
  ): Promise<TestClient> {
    homeDir = await mkdtemp(join(tmpdir(), 'acp-e2e-turn-'));
    model = createFakeModel();
    await model.listen();
    await writeKimiConfig(homeDir, {
      ...fakeModelConfig(model, { type: 'openai', capabilities: imageInput ? ['image_in'] : undefined }),
      ...defaults,
    });
    client = await createTestClient({ homeDir });
    await client.send('initialize', { protocolVersion: 1, clientCapabilities });
    if (clientCapabilities['terminal'] === true) installTerminalClient(client);
    return client;
  }

  it('drives initialize → new → prompt and streams the assistant text as agent_message_chunk', async () => {
    const c = await boot();
    model!.script(withUsage({ input: 0, output: 1, cacheRead: 0, cacheWrite: 0 }, say('hello from the scripted model')));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    expect(created.sessionId).toMatch(/^session_/);
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'say hi' }],
    });

    const chunk = await c.waitForSessionUpdate('agent_message_chunk', 10_000);
    const update = (
      chunk.params as { update?: { content?: { text?: string } } }
    ).update;
    expect(update?.content?.text).toContain('hello from the scripted model');

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(1);

    const usage = await c.waitForSessionUpdate('usage_update', 10_000);
    const usageUpdate = (
      usage.params as {
        update?: {
          used?: number;
          size?: number;
          cost?: unknown;
          _meta?: { usage?: Record<string, number> };
        };
      }
    ).update;
    expect(usageUpdate?.size).toBe(262144);
    expect(usageUpdate?.used).toBeGreaterThan(0);
    expect(usageUpdate?.cost).toBeUndefined();
    expect(usageUpdate?._meta?.usage).toEqual({
      inputTokens: 0,
      outputTokens: 1,
      totalTokens: 1,
      cacheReadInputTokens: 0,
      cacheCreationInputTokens: 0,
    });
  }, 30_000);

  it('maps the engine token usage onto usage_update _meta.usage (OpenAI/Codex fields)', async () => {
    const c = await boot();
    model!.script(withUsage({ input: 18, output: 5, cacheRead: 30, cacheWrite: 0 }, say('token report')));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    const prompt = await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'report usage' }],
    });
    expect((prompt as { stopReason: string }).stopReason).toBe('end_turn');

    const usage = await c.waitForSessionUpdate('usage_update', 10_000);
    const meta = (
      usage.params as { update?: { _meta?: { usageId?: string; usage?: Record<string, number> } } }
    ).update?._meta;
    expect(typeof meta?.usageId).toBe('string');
    expect(meta?.usage).toEqual({
      inputTokens: 48,
      outputTokens: 5,
      totalTokens: 53,
      cacheReadInputTokens: 30,
      cacheCreationInputTokens: 0,
    });
  }, 30_000);

  type UsageMeta = { usageId?: string; usage?: Record<string, number> };
  const FIRST_USAGE = { input: 11, output: 5, cacheRead: 30, cacheWrite: 7 };
  const SECOND_USAGE = { input: 2, output: 3, cacheRead: 40, cacheWrite: 0 };

  function usageReports(c: TestClient): (UsageMeta | undefined)[] {
    return c
      .sessionUpdates()
      .map((m) => (m.params as { update?: { sessionUpdate?: string; _meta?: UsageMeta } }).update)
      .filter((u) => u?.sessionUpdate === 'usage_update')
      .map((u) => u?._meta);
  }

  async function promptWithUsage(c: TestClient, sessionId: string, usage: UsageSpec) {
    const before = usageReports(c).length;
    model!.script(withUsage(usage, say('turn')));
    await c.send('session/prompt', { sessionId, prompt: [{ type: 'text', text: 'turn' }] });
    await vi.waitFor(
      () => {
        expect(usageReports(c).length).toBe(before + 1);
      },
      { timeout: 10_000 },
    );
    return usageReports(c).at(-1);
  }

  it('reports each turn its own tokens under a distinct usageId', async () => {
    const c = await boot();
    const { sessionId } = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = await promptWithUsage(c, sessionId, FIRST_USAGE);
    const second = await promptWithUsage(c, sessionId, SECOND_USAGE);
    expect(first?.usage).toMatchObject({ inputTokens: 48, outputTokens: 5 });
    expect(second?.usage).toEqual({
      inputTokens: 42,
      outputTokens: 3,
      totalTokens: 45,
      cacheReadInputTokens: 40,
      cacheCreationInputTokens: 0,
    });
    expect(second?.usageId).not.toBe(first?.usageId);
  }, 30_000);

  it('does not re-report restored session usage after a host restart', async () => {
    const c = await boot();
    const { sessionId } = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    await promptWithUsage(c, sessionId, FIRST_USAGE);
    await c.close();

    const restarted = await createTestClient({ homeDir: homeDir! });
    client = restarted;
    await restarted.send('initialize', { protocolVersion: 1, clientCapabilities: {} });
    await restarted.send('session/load', { sessionId, cwd: homeDir, mcpServers: [] });

    const report = await promptWithUsage(restarted, sessionId, SECOND_USAGE);
    expect(report?.usage).toMatchObject({ inputTokens: 42, outputTokens: 3 });
  }, 30_000);

  it('replays a file tool card at the session directory, even when the editor loads the session from another one', async () => {
    const c = await boot();
    const project = join(homeDir!, 'project');
    const elsewhere = join(homeDir!, 'elsewhere');
    await mkdir(project);
    await mkdir(elsewhere);
    await writeFile(join(project, 'notes.txt'), 'hello\n');
    model!.script(call('Read', { path: 'notes.txt' }, { id: 'call_read' }), say('read it'));

    const created = (await c.send('session/new', { cwd: project, mcpServers: [] })) as { sessionId: string };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    await c.send('session/prompt', { sessionId: created.sessionId, prompt: [{ type: 'text', text: 'read the notes' }] });

    const beforeLoad = c.sessionUpdates().length;
    await c.send('session/load', { sessionId: created.sessionId, cwd: elsewhere, mcpServers: [] });
    type ToolCallWire = { sessionUpdate?: string; toolCallId?: string; locations?: Array<{ path: string }> };
    const replayed = c
      .sessionUpdates()
      .slice(beforeLoad)
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .find((u) => u?.sessionUpdate === 'tool_call' && u.toolCallId?.endsWith(':call_read'));
    const located = replayed?.locations?.[0]?.path;

    expect(located).toBeDefined();
    expect(await realpath(located!)).toBe(await realpath(join(project, 'notes.txt')));
  }, 30_000);

  it.each([
    { optionId: 'plan_approve', expectedMode: 'default' },
    { optionId: 'plan_reject_and_exit', expectedMode: 'default' },
    { optionId: 'plan_approve', expectedMode: 'yolo', defaults: { defaultPlanMode: true, defaultPermissionMode: 'yolo' as const } },
  ])('uses editor files for plan review and reports $expectedMode after $optionId', async ({ optionId, expectedMode, defaults }) => {
    const c = await boot({ fs: { readTextFile: true, writeTextFile: true } }, false, defaults);
    const plan = '# Proposed plan\n\nUpdate the example documentation.\n';
    const permissions: RequestPermissionRequest[] = [];
    let planPath: string | undefined;
    c.onRequest('fs/read_text_file', async (params) => {
      const { path } = params as { path: string };
      try {
        return { content: await readFile(path, 'utf8') };
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') throw RequestError.resourceNotFound(path);
        throw error;
      }
    });
    c.onRequest('fs/write_text_file', async (params) => {
      const { path, content } = params as { path: string; content: string };
      await writeFile(path, content);
      return {};
    });
    c.onRequest('session/request_permission', (params) => {
      permissions.push(params as RequestPermissionRequest);
      return { outcome: { outcome: 'selected', optionId } };
    });

    model!.script(
      (request) => {
        planPath = /^Plan file: (.+)$/m.exec(request.remindersSinceReply.join('\n'))?.[1];
        if (planPath === undefined) throw new Error('The model did not receive the plan file in its plan mode reminder.');
        return write({ path: planPath, content: plan });
      },
      exitPlanMode(),
      ...(optionId === 'plan_approve' ? [say('The plan was approved.')] : []),
    );
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as NewSessionResponse;
    const { sessionId } = created;
    if (defaults === undefined) {
      await c.send('session/set_mode', { sessionId, modeId: 'plan' });
    }
    const start = c.sessionUpdates().length;
    const result = await c.send('session/prompt', { sessionId, prompt: [{ type: 'text', text: 'Prepare a plan.' }] });
    expect(result).toMatchObject({ stopReason: 'end_turn' });
    expect(permissions).toHaveLength(1);
    expect(permissions[0]?.toolCall.content).toContainEqual({
      type: 'content',
      content: { type: 'text', text: expect.stringContaining(plan.trim()) },
    });
    expect(await readFile(planPath!, 'utf8')).toBe(plan);
    const updates = () => c.sessionUpdates().slice(start).map(({ params }) => (params as { update: unknown }).update);
    await expect.poll(updates).toContainEqual({ sessionUpdate: 'current_mode_update', currentModeId: expectedMode });
    await expect.poll(updates, { timeout: 5_000 }).toContainEqual({
      sessionUpdate: 'config_option_update',
      configOptions: expect.arrayContaining([expect.objectContaining({ id: 'mode', currentValue: expectedMode })]),
    });
  }, 30_000);

  it('runs a tool call and bridges the approval request to the client', async () => {
    const c = await boot({ terminal: true });
    model!.script(call('Bash', { command: 'printf hello_from_bash > approval-probe.txt' }, { id: 'call_1' }));
    model!.script(say('ran it'));

    const permissionRequests: unknown[] = [];
    c.onRequest('session/request_permission', (params) => {
      permissionRequests.push(params);
      return { outcome: { outcome: 'selected', optionId: 'approve_once' } };
    });

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run echo' }],
    });

    await c.waitForSessionUpdate('tool_call', 10_000);
    await c.waitForSessionUpdate('tool_call_update', 10_000);

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(2);

    expect(permissionRequests).toHaveLength(1);
    const req = permissionRequests[0] as { toolCall?: { toolCallId?: string } };
    expect(req.toolCall?.toolCallId).toContain('call_1');

    type ToolCallUpdate = {
      sessionUpdate?: string;
      status?: string;
      content?: Array<{ content?: { text?: string } }>;
    };
    const terminal = c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallUpdate }).update)
      .find((u) => u?.sessionUpdate === 'tool_call_update' && u?.status === 'completed');
    expect(terminal).toBeDefined();
    expect(model!.requests()[1]?.rawBody).toContain('hello_from_bash');
  }, 30_000);

  it('keeps a command card on the editor terminal, without repeating its output as text, when the editor offers terminals', async () => {
    const c = await boot({ terminal: true });
    model!.script(call('Bash', { command: 'printf terminal_probe' }, { id: 'call_term' }), say('ran it'));
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as { sessionId: string };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const result = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run it' }],
    })) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests()[1]?.rawBody).toContain('delta_stream');

    type ToolCallWire = { sessionUpdate?: string; toolCallId?: string; content?: Array<{ type: string }> };
    const cardUpdates = c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .filter((u) => u?.sessionUpdate === 'tool_call_update' && u.toolCallId?.endsWith(':call_term'));
    expect(cardUpdates.at(-1)?.content).toEqual([{ type: 'terminal', terminalId: 'term-1' }]);
    expect(JSON.stringify(cardUpdates)).not.toContain('delta_stream');
  }, 30_000);

  it('bridges AskUserQuestion through elicitation/create for form-capable clients', async () => {
    const c = await boot({ elicitation: { form: {} } });
    model!.script(call('AskUserQuestion', {
      questions: [
        {
          question: 'Pick one',
          header: 'One',
          options: [{ label: 'A' }, { label: 'B' }],
          multi_select: false,
        },
        {
          question: 'Pick many',
          header: 'Many',
          options: [{ label: 'X' }, { label: 'Y' }, { label: 'Z' }],
          multi_select: true,
        },
      ],
    }, { id: 'call_q' }));
    model!.script(say('noted'));

    const elicitationRequests: unknown[] = [];
    c.onRequest('elicitation/create', (params) => {
      elicitationRequests.push(params);
      return { action: 'accept', content: { q0: 'B', q1: ['Z', 'X'] } };
    });
    const permissionRequests: unknown[] = [];
    c.onRequest('session/request_permission', (params) => {
      permissionRequests.push(params);
      return { outcome: { outcome: 'selected', optionId: 'approve_once' } };
    });

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const result = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'ask me things' }],
    })) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(2);

    expect(elicitationRequests).toHaveLength(1);
    expect(permissionRequests.filter((p) => JSON.stringify(p).includes('AskUserQuestion')))
      .toHaveLength(0);
    const elicitation = elicitationRequests[0] as {
      mode?: string;
      toolCallId?: string;
      requestedSchema?: { required?: string[]; properties?: Record<string, { type?: string }> };
    };
    expect(elicitation.mode).toBe('form');
    expect(elicitation.toolCallId).toContain('call_q');
    expect(elicitation.requestedSchema?.required).toEqual(['q0', 'q1']);
    expect(elicitation.requestedSchema?.properties?.['q0']?.type).toBe('string');
    expect(elicitation.requestedSchema?.properties?.['q1']?.type).toBe('array');

    const history = model!.requests()[1]?.rawBody;
    expect(history).toContain('\\"Pick one\\":\\"B\\"');
    expect(history).toContain('\\"Pick many\\":\\"X, Z\\"');
  }, 30_000);

  it('queues a second prompt behind a turn parked at an approval and answers it after', async () => {
    const c = await boot();
    const prompts = vi.spyOn(AcpSession.prototype, 'prompt');
    model!.script(call('Bash', { command: 'printf busy_probe > approval-probe.txt' }, { id: 'call_busy' }));
    model!.script(say('done'));
    model!.script(say('second answer'));

    let answerPermission: ((response: unknown) => void) | undefined;
    const permissionSeen = new Promise<void>((seen) => {
      c.onRequest('session/request_permission', () => {
        seen();
        return new Promise((resolve) => {
          answerPermission = resolve;
        });
      });
    });

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const firstPrompt = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run echo' }],
    });
    await permissionSeen;

    const secondPrompt = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'again' }],
    });
    let answered = false;
    void secondPrompt.then(() => { answered = true; });
    await vi.waitFor(() => { expect(prompts).toHaveBeenCalledTimes(2); });
    expect(answered).toBe(false);

    answerPermission!({ outcome: { outcome: 'selected', optionId: 'approve_once' } });
    const result = (await firstPrompt) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    const second = (await secondPrompt) as { stopReason: string };
    expect(second.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(3);
    expect(chunkTexts(c)).toContain('second answer');
  }, 30_000);

  it('settles as cancelled when cancel arrives while the launch is in flight', async () => {
    const c = await boot();
    model!.lane('main').unscripted('hang');
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run echo' }],
    });
    c.notify('session/cancel', { sessionId: created.sessionId });

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('cancelled');
  }, 30_000);

  it('attaches locations to a file tool call and its terminal update', async () => {
    const c = await boot();
    const filePath = join(homeDir!, 'note.txt');
    await writeFile(filePath, 'location probe');
    model!.script(call('Read', { path: filePath }, { id: 'call_read' }));
    model!.script(say('read it'));

    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'read the note' }],
    });

    type ToolCallWire = {
      sessionUpdate?: string;
      status?: string;
      locations?: Array<{ path: string; line?: number | null }>;
    };
    const updateOf = (m: unknown) => (m as { params?: { update?: ToolCallWire } }).params?.update;

    const createdNotification = await c.waitForSessionUpdate('tool_call', 10_000);
    expect(updateOf(createdNotification)?.status).toBe('pending');
    expect(updateOf(createdNotification)?.locations).toBeUndefined();

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');

    const updates = c.sessionUpdates().map(updateOf);
    const upgrade = updates.find(
      (u) => u?.sessionUpdate === 'tool_call_update' && u?.locations !== undefined,
    );
    expect(upgrade?.locations?.[0]?.path).toBe(slashPathOf(filePath));

    const terminal = updates.find(
      (u) => u?.sessionUpdate === 'tool_call_update' && u?.status === 'completed',
    );
    expect(terminal?.locations?.[0]?.path).toBe(slashPathOf(filePath));
  }, 30_000);

  it('settles as cancelled without launching a turn when cancel arrives during image compression', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'image', data: solidPngBase64(3600, 1800), mimeType: 'image/png' }],
    });
    c.notify('session/cancel', { sessionId: created.sessionId });
    const result = (await promptPromise) as { stopReason: string };

    expect(result.stopReason).toBe('cancelled');
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('compresses prompt images to the configured [image] max_edge_px before the model sees them', async () => {
    const c = await boot({}, true, { extra: { image: { max_edge_px: 1200 } } });
    model!.script(say('seen'));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const result = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'image', data: solidPngBase64(3600, 1800), mimeType: 'image/png' }],
    })) as { stopReason: string };

    expect(result.stopReason).toBe('end_turn');
    const sent = model!
      .requests()
      .map((request) => /data:image\/png;base64,([A-Za-z0-9+/=]+)/.exec(request.rawBody)?.[1])
      .find((data) => data !== undefined);
    const png = Buffer.from(sent ?? '', 'base64');
    expect({ width: png.readUInt32BE(16), height: png.readUInt32BE(20) }).toEqual({ width: 1200, height: 600 });
  }, 30_000);

  it('streams tool-call args deltas: lazy pending CREATE → cumulative update → started upgrade → completed', async () => {
    const c = await boot({ terminal: true }, true);
    model!.script(call('Bash', { command: 'echo delta_stream' }, { id: 'call_1', argumentChunks: 2 }));
    model!.script(say('done'));
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const bashResult = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run the command' }],
    })) as { stopReason: string };
    expect(bashResult.stopReason).toBe('end_turn');

    type ToolCallWire = {
      sessionUpdate?: string;
      toolCallId?: string;
      status?: string;
      title?: string;
      kind?: string;
      rawInput?: unknown;
      rawOutput?: unknown;
      content?: Array<{ type?: string; content?: { type?: string; text?: string } }>;
    };
    const updates = c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .filter((u) => u?.toolCallId?.endsWith(':call_1'));
    const textOf = (u: ToolCallWire | undefined) =>
      u?.content?.map((entry) => entry.content?.text ?? '').join('') ?? '';

    expect(updates[0]?.sessionUpdate).toBe('tool_call');
    expect(updates[0]?.status).toBe('pending');
    expect(updates[0]?.title).toBe('Bash');
    expect(updates[0]?.kind).toBe('execute');
    expect(updates[0]?.rawInput).toBeUndefined();
    expect(textOf(updates[0])).toBe('');

    const fullArgs = '{"command":"echo delta_stream"}';
    const partial = textOf(updates[1]);
    expect(updates[1]?.sessionUpdate).toBe('tool_call_update');
    expect(updates[1]?.status).toBe('in_progress');
    expect(partial.length).toBeGreaterThan(0);
    expect(partial.length).toBeLessThan(fullArgs.length);
    expect(fullArgs.startsWith(partial)).toBe(true);

    expect(updates[2]?.sessionUpdate).toBe('tool_call_update');
    expect(updates[2]?.status).toBe('in_progress');
    expect(textOf(updates[2])).toBe(fullArgs);

    expect(updates[3]?.sessionUpdate).toBe('tool_call_update');
    expect(updates[3]?.status).toBe('in_progress');
    expect(updates[3]?.kind).toBe('execute');
    expect(updates[3]?.rawInput).toEqual({ command: 'echo delta_stream' });

    expect(updates.at(-1)?.sessionUpdate).toBe('tool_call_update');
    expect(updates.at(-1)?.status).toBe('completed');
    expect(model!.requests()[1]?.rawBody).toContain('delta_stream');

    const mediaCallOffset = model!.requests().length;
    const mediaPath = join(homeDir!, 'picture.png');
    await writeFile(mediaPath, Buffer.from(solidPngBase64(1, 1), 'base64'));
    const args = JSON.stringify({ path: mediaPath });
    model!.script(call('ReadMediaFile', { path: mediaPath }, { id: 'call_media', argumentChunks: 2 }));
    model!.script(say('done'));

    const mediaResult = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'read the picture' }],
    })) as { stopReason: string };
    expect(mediaResult.stopReason).toBe('end_turn');

    const mediaUpdates = c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .filter((u) => u?.toolCallId?.endsWith(':call_media'));
    expect(mediaUpdates[0]?.sessionUpdate).toBe('tool_call');
    expect(mediaUpdates[0]?.status).toBe('pending');
    expect(mediaUpdates[0]?.title).toBe('ReadMediaFile');
    expect(mediaUpdates[0]?.kind).toBe('other');
    expect(mediaUpdates[0]?.rawInput).toBeUndefined();
    expect(textOf(mediaUpdates[0])).toBe('');
    const mediaPartial = textOf(mediaUpdates[1]);
    expect(mediaUpdates[1]?.sessionUpdate).toBe('tool_call_update');
    expect(mediaUpdates[1]?.status).toBe('in_progress');
    expect(mediaPartial.length).toBeGreaterThan(0);
    expect(mediaPartial.length).toBeLessThan(args.length);
    expect(args.startsWith(mediaPartial)).toBe(true);
    expect(mediaUpdates[2]?.sessionUpdate).toBe('tool_call_update');
    expect(mediaUpdates[2]?.status).toBe('in_progress');
    expect(textOf(mediaUpdates[2])).toBe(args);
    expect(mediaUpdates[3]?.sessionUpdate).toBe('tool_call_update');
    expect(mediaUpdates[3]?.status).toBe('in_progress');
    expect(mediaUpdates[3]?.kind).toBe('other');
    expect(mediaUpdates[3]?.rawInput).toEqual({ path: mediaPath });

    const terminal = mediaUpdates.at(-1);
    expect(terminal?.sessionUpdate).toBe('tool_call_update');
    expect(terminal?.status).toBe('completed');
    expect(terminal?.rawOutput).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          type: 'image_url',
          imageUrl: expect.objectContaining({ url: expect.any(String) }),
        }),
      ]),
    );
    expect(JSON.stringify(terminal?.rawOutput)).not.toContain('"source"');
    expect(model!.requests()[mediaCallOffset + 1]?.rawBody).toContain('picture.png');

    const beforeLoad = c.sessionUpdates().length;
    await c.send('session/load', { sessionId: created.sessionId, cwd: homeDir, mcpServers: [] });
    const replayedUpdates = c
      .sessionUpdates()
      .slice(beforeLoad)
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .filter((u) => u?.toolCallId?.endsWith(':call_media') && u.status === 'completed');
    expect(replayedUpdates).toHaveLength(1);
    expect(replayedUpdates[0]?.content).toEqual(
      expect.arrayContaining([
        { type: 'content', content: { type: 'text', text: '[image_url]' } },
      ]),
    );
    expect(JSON.stringify(replayedUpdates)).not.toContain('"source"');
  }, 30_000);

  it('refreshes the tool card title on a status progress update and drops other progress kinds', async () => {
    const c = await boot();
    model!.script(call('Bash', { command: 'sleep 1 && echo progress_done' }, { id: 'call_1' }));
    model!.script(say('done'));
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));

    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run it' }],
    });

    const create = await c.waitForSessionUpdate('tool_call', 10_000);
    const wireId = (create.params as { update?: { toolCallId?: string } }).update?.toolCallId;
    const turnId = Number(wireId?.split(':')[0]);
    const session = getLiveSessionById(c.server.core.accessor, created.sessionId);
    const agentHandle = session?.accessor.get(IAgentLifecycleService).handleOf('main');
    const bus = agentHandle?.accessor.get(IEventBus);
    expect(bus).toBeDefined();
    bus!.publish(
      new ToolUpdated({
        agentId: 'main',
        origin: 'loop',
        turnId,
        toolCallId: 'call_1',
        taskId: 'task-1',
        status: 'running',
        detached: false,
        fields: {},
        output: { offset: 0, text: 'raw-stdout-bytes' },
      }),
    );
    bus!.publish(
      new ToolUpdated({
        agentId: 'main',
        origin: 'loop',
        turnId,
        toolCallId: 'call_1',
        taskId: 'task-1',
        status: 'running',
        detached: false,
        fields: { status: 'Still working…' },
      }),
    );

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');

    type ToolCallWire = { sessionUpdate?: string; toolCallId?: string; title?: string };
    const updates = c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallWire }).update)
      .filter((u) => u?.toolCallId === wireId);
    expect(
      updates.some((u) => u?.sessionUpdate === 'tool_call_update' && u?.title === 'Still working…'),
    ).toBe(true);
    expect(updates.some((u) => u?.title === 'raw-stdout-bytes')).toBe(false);
  }, 30_000);

  it('maps core llm.delta.part events to ACP chunks and resets stream tool ids on retry and step end', async () => {
    const c = await boot();
    model!.script(held('acp-core-deltas', say('done')));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as { sessionId: string };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'stream' }],
    });
    await model!.hold('acp-core-deltas').reached();

    const session = getLiveSessionById(c.server.core.accessor, created.sessionId)!;
    const bus = session.accessor.get(IAgentLifecycleService).handleOf('main')!.accessor.get(IEventBus);
    const emit = (event: CoreLoopEvent['event']): void => {
      bus.publish(new CoreLoopEvent({ agentId: 'main', event }));
    };

    emit({ type: 'llm.delta.part', turnId: 0, step: 1, block: 0, part: { type: 'text', text: 'Hello ' } });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, block: 0, part: { type: 'think', think: 'pondering' } });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, block: 0, part: { type: 'think', think: 'secret-thought', hidden: true } });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, part: { type: 'tool_call_part', index: 42, argumentsPart: 'orphan-before-function' } });

    emit({
      type: 'llm.delta.part',
      turnId: 0,
      step: 1,
      part: { type: 'function', id: 'call_step1', name: 'Bash', arguments: '', _streamIndex: 0 },
    });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, part: { type: 'tool_call_part', index: 0, argumentsPart: '{"command":' } });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, part: { type: 'tool_call_part', index: 0, argumentsPart: '"echo hi"}' } });

    emit({
      type: 'llm.retry',
      turnId: 0,
      step: 1,
      reason: 'backoff',
      failedAttempt: 1,
      nextAttempt: 2,
      maxAttempts: 3,
      delayMs: 0,
      error: { kind: 'rate_limit', message: 'slow down', requestId: null, retryAfterMs: null, headers: null, retryable: true },
    });
    emit({ type: 'llm.delta.part', turnId: 0, step: 1, part: { type: 'tool_call_part', index: 0, argumentsPart: 'orphan-after-retry' } });

    emit({
      type: 'llm.delta.part',
      turnId: 0,
      step: 2,
      part: { type: 'function', id: 'call_step2', name: 'Read', arguments: '', _streamIndex: 0 },
    });
    emit({ type: 'step.ended', turnId: 0, step: 2, outcome: { type: 'continue' } });
    emit({ type: 'llm.delta.part', turnId: 0, step: 2, part: { type: 'tool_call_part', index: 0, argumentsPart: 'orphan-after-step-end' } });

    await vi.waitFor(() => {
      const text = JSON.stringify(c.sessionUpdates());
      expect(text).toContain('pondering');
      expect(text).toContain('{\\"command\\":\\"echo hi\\"}');
      expect(text).toContain('call_step2');
    }, 10_000);

    model!.hold('acp-core-deltas').release();
    expect(await promptPromise).toEqual({ stopReason: 'end_turn' });

    type Update = {
      sessionUpdate?: string;
      toolCallId?: string;
      status?: string;
      title?: string;
      content?: { type: string; text?: string };
    };
    const updates = c.sessionUpdates().map((m) => (m.params as { update: Update }).update);
    const serialized = JSON.stringify(updates);
    expect(serialized).not.toContain('secret-thought');
    expect(serialized).not.toContain('orphan-before-function');
    expect(serialized).not.toContain('orphan-after-retry');
    expect(serialized).not.toContain('orphan-after-step-end');

    const step1 = updates.filter((u) => u.toolCallId === '0:call_step1');
    expect(step1[0]).toMatchObject({ sessionUpdate: 'tool_call', status: 'pending', title: 'Bash' });
    expect(step1.at(-1)).toMatchObject({
      sessionUpdate: 'tool_call_update',
      status: 'in_progress',
      content: [{ type: 'content', content: { type: 'text', text: '{"command":"echo hi"}' } }],
    });
    expect(updates.filter((u) => u.toolCallId === '0:call_step2')).toHaveLength(1);
  }, 30_000);

  it('shows what a running command has printed when the editor offers no terminal', async () => {
    const c = await boot();
    model!.script(call('Bash', { command: "printf 'rea%s\\n' dy; sleep 30" }, { id: 'call_slow' }));
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as { sessionId: string };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run the slow command' }],
    });

    type ToolCallWire = {
      sessionUpdate?: string;
      toolCallId?: string;
      status?: string;
      content?: Array<{ type: string; content?: { type: string; text?: string } }>;
    };
    const cardUpdates = () =>
      c
        .sessionUpdates()
        .map((m) => (m.params as { update?: ToolCallWire }).update)
        .filter((u) => u?.sessionUpdate === 'tool_call_update' && u.toolCallId?.endsWith(':call_slow'))
        .map((u) => ({ status: u?.status, text: (u?.content ?? []).map((part) => part.content?.text ?? '').join('') }));
    await vi.waitFor(() => {
      expect(cardUpdates().map((u) => u.text)).toContain('ready\n');
    }, 10_000);
    expect(cardUpdates().map((u) => u.status)).not.toEqual(expect.arrayContaining(['completed']));
    expect(cardUpdates().map((u) => u.status)).not.toEqual(expect.arrayContaining(['failed']));

    c.notify('session/cancel', { sessionId: created.sessionId });
    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('cancelled');
    expect(cardUpdates().at(-1)?.status).toBe('failed');
    expect(cardUpdates().at(-1)?.text).toContain('ready');
  }, 30_000);

  describe('when the editor learns the turn id only after the model has called a tool', () => {
    type ReactToPending = (pending: readonly Interaction[], release: () => void) => void;

    const releaseOnceAnInteractionIsPending: ReactToPending = (pending, release) => {
      if (pending.length > 0) release();
    };

    function holdLaunch(react: ReactToPending, land: (launched: unknown) => unknown = (launched) => launched): () => void {
      let releaseLaunch!: () => void;
      const launchHeld = new Promise<void>((resolve) => {
        releaseLaunch = resolve;
      });
      const sessions = AcpSession.prototype as unknown as {
        driveLaunch(this: AcpSession, launch: Promise<unknown>): Promise<unknown>;
      };
      const driveLaunch = sessions.driveLaunch;
      const heldLaunch = vi.spyOn(sessions, 'driveLaunch').mockImplementation(function (this: AcpSession, launch) {
        return driveLaunch.call(
          this,
          launch.then(async (launched) => {
            await launchHeld;
            return land(launched);
          }),
        );
      });
      const bridges = AcpInteractionBridge.prototype as unknown as {
        onPendingChanged(this: AcpInteractionBridge, pending: readonly Interaction[]): void;
      };
      const onPendingChanged = bridges.onPendingChanged;
      const watchedBridge = vi.spyOn(bridges, 'onPendingChanged').mockImplementation(function (this: AcpInteractionBridge, pending) {
        onPendingChanged.call(this, pending);
        react(pending, releaseLaunch);
      });
      return () => {
        heldLaunch.mockRestore();
        watchedBridge.mockRestore();
      };
    }

    type WireToolCall = { sessionUpdate?: string; toolCallId?: string; rawInput?: { questions?: unknown[] } };
    type WirePermission = { toolCall?: { toolCallId?: string } };

    function permissionRequestIndex(c: TestClient): number {
      return c.received.findIndex((m) => m.method === 'session/request_permission');
    }

    function announcedIndex(c: TestClient, toolCallId: string | undefined, matches: (update: WireToolCall) => boolean): number {
      return c.received.findIndex((m) => {
        if (m.method !== 'session/update') return false;
        const update = (m.params as { update?: WireToolCall }).update;
        return update !== undefined && update.toolCallId === toolCallId && matches(update);
      });
    }

    async function prompt(c: TestClient, text: string): Promise<string> {
      const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as { sessionId: string };
      await c.waitForSessionUpdate('available_commands_update', 10_000);
      const result = (await c.send('session/prompt', {
        sessionId: created.sessionId,
        prompt: [{ type: 'text', text }],
      })) as { stopReason: string };
      return result.stopReason;
    }

    it('announces every question of the tool call before asking the editor the first one', async () => {
      const restore = holdLaunch(releaseOnceAnInteractionIsPending);
      try {
        const c = await boot();
        model!.script(askUserQuestion({
          questions: [
            { question: 'Which database should we use?', header: 'Database', options: [{ label: 'Postgres' }, { label: 'SQLite' }], multi_select: false },
            { question: 'Which cache should we use?', header: 'Cache', options: [{ label: 'Redis' }, { label: 'None' }], multi_select: false },
          ],
        }, { id: 'call_q' }));
        model!.script(say('noted'));
        c.onRequest('session/request_permission', () => ({ outcome: { outcome: 'selected', optionId: 'q0_opt_1' } }));

        expect(await prompt(c, 'Help me set up storage.')).toBe('end_turn');

        const asked = permissionRequestIndex(c);
        expect(asked).toBeGreaterThanOrEqual(0);
        const toolCallId = (c.received[asked]!.params as WirePermission).toolCall?.toolCallId;
        expect(toolCallId).toMatch(/:call_q$/);
        const announced = announcedIndex(c, toolCallId, (update) => update.rawInput?.questions?.length === 2);
        expect(announced).toBeGreaterThanOrEqual(0);
        expect(announced).toBeLessThan(asked);
      } finally {
        restore();
      }
    }, 30_000);

    it('shows the tool call to the editor before asking it to approve the call', async () => {
      const restore = holdLaunch(releaseOnceAnInteractionIsPending);
      try {
        const c = await boot();
        model!.script(write({ path: 'late-turn.txt', content: 'written after approval\n' }, { id: 'call_w' }));
        model!.script(say('done'));
        c.onRequest('session/request_permission', () => ({ outcome: { outcome: 'selected', optionId: 'approve_once' } }));

        expect(await prompt(c, 'Write the file.')).toBe('end_turn');

        const asked = permissionRequestIndex(c);
        expect(asked).toBeGreaterThanOrEqual(0);
        const toolCallId = (c.received[asked]!.params as WirePermission).toolCall?.toolCallId;
        expect(toolCallId).toMatch(/:call_w$/);
        const announced = announcedIndex(c, toolCallId, (update) => update.sessionUpdate === 'tool_call');
        expect(announced).toBeGreaterThanOrEqual(0);
        expect(announced).toBeLessThan(asked);
        expect(await readFile(join(homeDir!, 'late-turn.txt'), 'utf8')).toBe('written after approval\n');
      } finally {
        restore();
      }
    }, 30_000);

    it('still asks the editor to approve the call when the prompt fails before the editor learns the turn id', async () => {
      const restore = holdLaunch(releaseOnceAnInteractionIsPending, () => {
        throw new Error('the prompt launch was lost');
      });
      try {
        const c = await boot();
        model!.script(write({ path: 'lost-launch.txt', content: 'written after approval\n' }, { id: 'call_w' }));
        model!.script(say('done'));
        c.onRequest('session/request_permission', () => ({ outcome: { outcome: 'selected', optionId: 'approve_once' } }));

        await expect(prompt(c, 'Write the file.')).rejects.toThrow('session prompt failed');

        await vi.waitFor(() => {
          expect(model!.requests()).toHaveLength(2);
        }, 10_000);
        const asked = permissionRequestIndex(c);
        expect(asked).toBeGreaterThanOrEqual(0);
        expect((c.received[asked]!.params as WirePermission).toolCall?.toolCallId).toMatch(/:call_w$/);
        expect(await readFile(join(homeDir!, 'lost-launch.txt'), 'utf8')).toBe('written after approval\n');
      } finally {
        restore();
      }
    }, 30_000);

    it('does not ask the editor about a call the user stopped before the editor learned the turn id', async () => {
      let stopTurn = (): void => undefined;
      let stopped = false;
      const restore = holdLaunch((pending, release) => {
        if (pending.length > 0) {
          stopped = true;
          stopTurn();
          return;
        }
        if (stopped) release();
      });
      try {
        const c = await boot();
        model!.script(write({ path: 'stopped.txt', content: 'never written\n' }, { id: 'call_w' }));
        c.onRequest('session/request_permission', () => ({ outcome: { outcome: 'cancelled' } }));
        const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as { sessionId: string };
        await c.waitForSessionUpdate('available_commands_update', 10_000);
        stopTurn = () => {
          c.notify('session/cancel', { sessionId: created.sessionId });
        };

        const result = (await c.send('session/prompt', {
          sessionId: created.sessionId,
          prompt: [{ type: 'text', text: 'Write the file.' }],
        })) as { stopReason: string };

        expect(stopped).toBe(true);
        expect(result.stopReason).toBe('cancelled');
        expect(c.received.filter((m) => m.method === 'session/request_permission')).toEqual([]);
        await expect(readFile(join(homeDir!, 'stopped.txt'), 'utf8')).rejects.toThrow();
      } finally {
        restore();
      }
    }, 30_000);
  });

  function agentLoop(c: TestClient, sessionId: string): IAgentLoopService {
    const session = getLiveSessionById(c.server.core.accessor, sessionId)!;
    return session.accessor.get(IAgentLifecycleService).handleOf('main')!.accessor.get(IAgentLoopService);
  }

  function injectNotification(c: TestClient, sessionId: string, promptId: string, text: string): void {
    const session = getLiveSessionById(c.server.core.accessor, sessionId);
    const agentHandle = session?.accessor.get(IAgentLifecycleService).handleOf('main');
    const loop = agentHandle?.accessor.get(IAgentLoopService);
    expect(loop).toBeDefined();
    loop!.notify(
      createUserMessage(text, {
        promptId,
        origin: { kind: 'injection', variant: 'test_notification' } as PromptOrigin,
      }),
    );
  }

  function chunkTexts(c: TestClient): string[] {
    return c
      .sessionUpdates()
      .map((m) => (m.params as { update?: { sessionUpdate?: string; content?: { text?: string } } }).update)
      .filter((u) => u?.sessionUpdate === 'agent_message_chunk')
      .map((u) => u?.content?.text ?? '');
  }

  it('advertises native steering in initialize _meta', async () => {
    homeDir = await mkdtemp(join(tmpdir(), 'acp-e2e-turn-'));
    model = createFakeModel();
    await model.listen();
    await writeKimiConfig(homeDir, fakeModelConfig(model, { type: 'openai' }));
    client = await createTestClient({ homeDir });
    const init = (await client.send('initialize', {
      protocolVersion: 1,
      clientCapabilities: {},
    })) as { _meta?: { steering?: { supported?: boolean; waitForCompletion?: boolean } } };
    expect(init._meta?.steering?.supported).toBe(true);
    expect(init._meta?.steering?.waitForCompletion).toBe(true);
  }, 30_000);

  it('injects a steering prompt into the running turn and settles with it', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const gate = model!.hold('gate');
    model!.script(held('gate', say('main answer')));
    const prompt1 = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'main question' }],
    });
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    model!.script(say('answer with the steer included'));
    const admission = vi.spyOn(agentLoop(c, created.sessionId), 'notifyClient');
    const steerPromise = c.send('_session/steering', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'also consider this' }],
      waitForCompletion: true,
    });
    await vi.waitFor(() => { expect(admission).toHaveBeenCalledTimes(1); });
    await admission.mock.results[0]!.value;
    gate.release();

    const result1 = (await prompt1) as { stopReason: string };
    expect(result1.stopReason).toBe('end_turn');
    const steered = (await steerPromise) as { outcome: string; stopReason: string };
    expect(steered.outcome).toBe('injected');
    expect(steered.stopReason).toBe('end_turn');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(2); }, { timeout: 10_000 });
    expect(chunkTexts(c)).toContain('answer with the steer included');
  }, 30_000);

  it('settles an idle steer even when its turn ends before the launch returns', async () => {
    const c = await boot();
    model!.script(say('steer answer'));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const loop = agentLoop(c, created.sessionId);
    const notify = loop.notifyClient.bind(loop);
    vi.spyOn(loop, 'notifyClient').mockImplementationOnce(async (input) => {
      const admission = await notify(input);
      await c.waitForSessionUpdate('usage_update');
      return admission;
    });
    const steered = (await c.send('_session/steering', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'question via steering' }],
      waitForCompletion: true,
    })) as { outcome: string; stopReason: string };
    expect(steered.outcome).toBe('startedNewTurn');
    expect(steered.stopReason).toBe('end_turn');
    expect(chunkTexts(c)).toContain('steer answer');
  }, 30_000);

  it.each(['before admission', 'while running'])('cancels an idle steer %s', async (when) => {
    const c = await boot();
    const { sessionId } = await c.send('session/new', { cwd: homeDir, mcpServers: [] }) as NewSessionResponse;
    const gate = model!.hold('steer');
    model!.script(held('steer', say('must not finish')));
    const loop = agentLoop(c, sessionId);
    if (when === 'before admission') {
      const cancel = vi.spyOn(AcpSession.prototype, 'cancel');
      const notify = loop.notifyClient.bind(loop);
      vi.spyOn(loop, 'notifyClient').mockImplementationOnce(async (input) => {
        c.notify('session/cancel', { sessionId });
        await vi.waitUntil(() => cancel.mock.calls.length > 0);
        const admission = await notify(input);
        await gate.reached();
        return admission;
      });
    }
    const pending = c.send('_session/steering', {
      sessionId, prompt: [{ type: 'text', text: 'standalone' }], waitForCompletion: true,
    });
    try {
      await gate.reached();
      if (when === 'while running') c.notify('session/cancel', { sessionId });
      await expect(pending).resolves.toMatchObject({ stopReason: 'cancelled' });
      await vi.waitFor(() => expect(loop.snapshot().state).toBe('idle'));
    } finally {
      gate.release();
    }
  }, 30_000);

  it('aborting a steering request does not stop the original prompt', async () => {
    const c = await boot();
    const { sessionId } = await c.send('session/new', { cwd: homeDir, mcpServers: [] }) as NewSessionResponse;
    const sessions = vi.spyOn(AcpSession.prototype, 'prompt');
    const gate = model!.hold('foreground');
    const adopted = model!.hold('adopted');
    model!.script(held('foreground', say('answer')), held('adopted', say('answer with steer')));
    const pending = c.send('session/prompt', { sessionId, prompt: [{ type: 'text', text: 'main' }] });
    try {
      await gate.reached();
      const session = sessions.mock.contexts[0] as AcpSession;
      const notify = vi.spyOn(agentLoop(c, sessionId), 'notifyClient');
      const blocks = [{ type: 'text' as const, text: 'steer' }];
      await expect(session.steer(blocks, true, AbortSignal.abort())).resolves.toMatchObject({ stopReason: 'cancelled' });
      expect(notify).not.toHaveBeenCalled();
      const controller = new AbortController();
      const steer = session.steer(blocks, true, controller.signal);
      await adopted.reached();
      controller.abort();
      await expect(steer).resolves.toMatchObject({ stopReason: 'cancelled' });
    } finally {
      gate.release();
      adopted.release();
    }
    await expect(pending).resolves.toMatchObject({ stopReason: 'end_turn' });
    expect(chunkTexts(c)).toContain('answer with steer');
  }, 30_000);

  it('settles an adopted steering call as cancelled on session/cancel', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = model!.hold('first');
    const second = model!.hold('second');
    model!.script(held('first', say('main answer')));
    model!.script(held('second', say('answer with the steer included')));
    const prompt1 = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'main question' }],
    });
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    const steerPromise = c.send('_session/steering', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'also consider this' }],
      waitForCompletion: true,
    });
    await vi.waitFor(() => { expect(model!.requests().length).toBe(2); }, { timeout: 10_000 });

    c.notify('session/cancel', { sessionId: created.sessionId });
    const steered = (await steerPromise) as { outcome: string; stopReason: string };
    expect(steered.outcome).toBe('injected');
    expect(steered.stopReason).toBe('cancelled');

    first.release();
    second.release();
    await prompt1;
  }, 30_000);

  it('holds a prompt submitted during an engine-internal turn and answers it once the queue drains', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = model!.hold('first');
    model!.script(held('first', say('notification turn work')));
    injectNotification(c, created.sessionId, 'task:test:completed', '<notification>task done</notification>');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'user question' }],
    });
    let answered = false;
    void promptPromise.then(() => { answered = true; });
    await vi.waitFor(() => { expect(agentLoop(c, created.sessionId).snapshot().queue).toHaveLength(1); });
    expect(answered).toBe(false);

    model!.script(say('answer after the queue'));
    first.release();

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(2); }, { timeout: 10_000 });

    const texts = chunkTexts(c);
    expect(texts.indexOf('notification turn work')).toBeGreaterThanOrEqual(0);
    expect(texts.indexOf('answer after the queue')).toBeGreaterThan(texts.indexOf('notification turn work'));

    await vi.waitFor(() => expect(usageReports(c)).toHaveLength(2));
    const states = c.sessionUpdates().flatMap((m) => {
      const { update } = m.params as { update: { _meta?: { jaz?: { stateUpdate?: { state: string } } } } };
      return update._meta?.jaz?.stateUpdate?.state ?? [];
    });
    expect(states).toEqual(['working', 'idle', 'working', 'idle']);
  }, 30_000);

  it('rolls a prompt_only flush into the follow-up notification turn instead of settling empty', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = model!.hold('first');
    model!.script(held('first', withUsage(FIRST_USAGE, say('notify one work'))));
    injectNotification(c, created.sessionId, 'task:one:completed', '<notification>one</notification>');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'queued user question' }],
    });
    await vi.waitFor(() => { expect(agentLoop(c, created.sessionId).snapshot().queue).toHaveLength(1); });
    injectNotification(c, created.sessionId, 'task:two:completed', '<notification>two</notification>');

    model!.script(withUsage(SECOND_USAGE, say('notify two answers the question')));
    first.release();

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(2); }, { timeout: 10_000 });
    expect(chunkTexts(c)).toContain('notify two answers the question');
    await vi.waitFor(() => {
      expect(usageReports(c).map((report) => report?.usage?.['outputTokens'])).toEqual([5, 3]);
    });
  }, 30_000);

  type WorkUpdate = {
    sessionUpdate?: string;
    asyncTaskId?: string;
    state?: string;
    canStop?: boolean;
    _meta?: { jaz?: { stateUpdate?: { state?: string; tasks?: string[] } } };
  };

  const workUpdates = (c: TestClient): WorkUpdate[] =>
    c
      .sessionUpdates()
      .map((m) => (m.params as { update?: WorkUpdate }).update ?? {})
      .filter((u) => u._meta?.jaz?.stateUpdate !== undefined || u.asyncTaskId !== undefined);

  const backgroundSleep = (id: string, seconds: number) => call('Bash', {
    command: `sleep ${seconds}`, description: 'nap', run_in_background: true,
  }, { id });

  async function bootBackground(): Promise<{ c: TestClient; sessionId: string }> {
    const c = await boot();
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    return { c, sessionId: created.sessionId };
  }

  it('answers session/prompt only after the turns mid-turn background notifications start', async () => {
    const { c, sessionId } = await bootBackground();
    model!.script(batch(backgroundSleep('call_a', 1), backgroundSleep('call_b', 1)));
    model!.script(call('Bash', { command: 'sleep 3' }, { id: 'call_fg' }));
    model!.script(say('read the finished task'));

    const result = (await c.send('session/prompt', {
      sessionId,
      prompt: [{ type: 'text', text: 'run it' }],
    })) as { stopReason: string };

    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(3);
    const response = c.received.findIndex((m) => (m.result as { stopReason?: string } | undefined)?.stopReason !== undefined);
    const answer = c.received.findIndex(
      (m) => (m.params as { update?: { content?: { text?: string } } } | undefined)?.update?.content?.text === 'read the finished task',
    );
    expect(answer).toBeGreaterThanOrEqual(0);
    expect(answer).toBeLessThan(response);
    const updates = workUpdates(c);
    const tasks = updates.filter((u) => u.sessionUpdate === 'async_task_spawned').map((u) => u.asyncTaskId);
    expect(tasks).toHaveLength(2);
    const states = updates.flatMap((u) => u._meta?.jaz?.stateUpdate ?? []);
    expect(states).toEqual([
      { state: 'working', tasks: [] },
      { state: 'idle', stopReason: 'end_turn', tasks: expect.any(Array) },
    ]);
    expect(states[1]?.tasks?.toSorted()).toEqual(tasks.toSorted());
  }, 30_000);

  it('reports the run a background task starts after the prompt with the task it took in', async () => {
    const { c, sessionId } = await bootBackground();
    model!.script(backgroundSleep('call_bg', 1));
    model!.script(say('started in the background'));
    model!.script(say('the task finished'));

    const result = (await c.send('session/prompt', {
      sessionId,
      prompt: [{ type: 'text', text: 'run it' }],
    })) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(2);

    await vi.waitFor(() => { expect(workUpdates(c)).toHaveLength(6); }, { timeout: 10_000 });
    const updates = workUpdates(c);
    const task = updates[1]?.asyncTaskId;
    expect(updates.map((u) => u.sessionUpdate === 'session_info_update' ? u._meta?.jaz?.stateUpdate : u.state)).toEqual([
      { state: 'working', tasks: [] },
      undefined,
      { state: 'idle', stopReason: 'end_turn', tasks: [] },
      'completed',
      { state: 'working', tasks: [task] },
      { state: 'idle', stopReason: 'end_turn', tasks: [] },
    ]);
    expect(chunkTexts(c)).toContain('the task finished');
  }, 30_000);

  it('stops a background task on _session/async_task/stop', async () => {
    const { c, sessionId } = await bootBackground();
    model!.script(backgroundSleep('call_bg', 30));
    model!.script(say('started in the background'));
    model!.script(say('the task was stopped'));
    await c.send('session/prompt', { sessionId, prompt: [{ type: 'text', text: 'run it' }] });

    const spawned = workUpdates(c).find((u) => u.sessionUpdate === 'async_task_spawned');
    expect(spawned?.canStop).toBe(true);
    const stop = { sessionId, asyncTaskId: spawned!.asyncTaskId };
    expect(await c.send('_session/async_task/stop', stop)).toEqual({ stopped: true });
    await vi.waitFor(() => {
      expect(workUpdates(c).find((u) => u.sessionUpdate === 'async_task_state_update')?.state).toBe('stopped');
    }, { timeout: 10_000 });
    expect(await c.send('_session/async_task/stop', stop)).toEqual({ stopped: false });
    await vi.waitFor(() => { expect(chunkTexts(c)).toContain('the task was stopped'); });
  }, 30_000);

  it('cancels a prompt still queued behind an engine-internal turn', async () => {
    const c = await boot();
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = model!.hold('first');
    model!.script(held('first', say('notify work')));
    injectNotification(c, created.sessionId, 'task:test:completed', '<notification>one</notification>');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    const promptPromise = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'queued message' }],
    });
    await vi.waitFor(() => { expect(agentLoop(c, created.sessionId).snapshot().queue).toHaveLength(1); });
    c.notify('session/cancel', { sessionId: created.sessionId });

    const result = (await promptPromise) as { stopReason: string };
    expect(result.stopReason).toBe('cancelled');

    first.release();
    await agentLoop(c, created.sessionId).settled();
    expect(agentLoop(c, created.sessionId).snapshot().queue).toHaveLength(0);
    expect(model!.requests().length).toBe(1);
  }, 30_000);

  it('queues a second prompt behind the in-flight one and answers both in order', async () => {
    const c = await boot();
    const prompts = vi.spyOn(AcpSession.prototype, 'prompt');
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const first = model!.hold('first');
    model!.script(held('first', say('first answer')));
    const prompt1 = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'first' }],
    });
    await vi.waitFor(() => { expect(model!.requests().length).toBe(1); }, { timeout: 10_000 });

    model!.script(say('second answer'));
    const prompt2 = c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'second' }],
    });
    let answered = false;
    void prompt2.then(() => { answered = true; });
    await vi.waitFor(() => { expect(prompts).toHaveBeenCalledTimes(2); });
    expect(answered).toBe(false);
    expect(model!.requests().length).toBe(1);

    first.release();
    const result1 = (await prompt1) as { stopReason: string };
    const result2 = (await prompt2) as { stopReason: string };
    expect(result1.stopReason).toBe('end_turn');
    expect(result2.stopReason).toBe('end_turn');
    await vi.waitFor(() => { expect(model!.requests().length).toBe(2); }, { timeout: 10_000 });

    const texts = chunkTexts(c);
    expect(texts.indexOf('first answer')).toBeGreaterThanOrEqual(0);
    expect(texts.indexOf('second answer')).toBeGreaterThan(texts.indexOf('first answer'));
  }, 30_000);
});

describe('mapPromptLaunchError', () => {
  it('maps an auth-coded rejection to auth_required (-32000)', () => {
    const error = Object.assign(new Error('Provider returned 401'), {
      code: 'provider.auth_error',
    });
    const mapped = mapPromptLaunchError(error, 'sess-x');
    expect(mapped.code).toBe(-32000);
  });

  it('maps turn.agent_busy to invalidRequest (-32600)', () => {
    const error = Object.assign(new Error('Cannot activate skill while another turn is active'), {
      code: 'turn.agent_busy',
    });
    const mapped = mapPromptLaunchError(error, 'sess-x');
    expect(mapped.code).toBe(-32600);
  });

  it('maps a generic rejection to a fixed internalError without leaking the raw message', () => {
    const mapped = mapPromptLaunchError(new Error('boom internal secret'), 'sess-x');
    expect(mapped.code).toBe(-32603);
    expect(mapped.message).toBe('Internal error: session prompt failed');
    expect(JSON.stringify(mapped)).not.toContain('boom internal secret');
  });
});

describe('acp-server prompt error hygiene', () => {
  let homeDir: string | undefined;
  let client: TestClient | undefined;

  afterEach(async () => {
    if (client !== undefined) {
      await client.close();
      client = undefined;
    }
    if (homeDir !== undefined) {
      await removeDirectory(homeDir);
      homeDir = undefined;
    }
  });

  it('a launch failure settles as a fixed internalError and never leaks the engine message', async () => {
    homeDir = await mkdtemp(join(tmpdir(), 'acp-prompt-error-'));
    client = await createTestClient({ homeDir });
    const c = client;
    await c.send('initialize', { protocolVersion: 1, clientCapabilities: {} });
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };

    await c.server.klient.session(created.sessionId).delete();

    let captured: unknown;
    try {
      await c.send('session/prompt', {
        sessionId: created.sessionId,
        prompt: [{ type: 'text', text: 'hi' }],
      });
    } catch (error) {
      captured = error;
    }
    const serialized = JSON.stringify((captured as Error)?.message ?? String(captured));
    expect(serialized).toContain('-32603');
    expect(serialized).toContain('session prompt failed');
    expect(serialized).not.toContain('session not found');
    expect(serialized).not.toContain(created.sessionId);
  }, 30_000);
});

describe('acp-server builtin slash commands (local execution, no LLM turn)', () => {
  let homeDir: string | undefined;
  let client: TestClient | undefined;
  let model: FakeModel | undefined;

  afterEach(async () => {
    if (client !== undefined) {
      await client.close();
      client = undefined;
    }
    if (model !== undefined) {
      const current = model;
      model = undefined;
      try {
        current.verify();
      } finally {
        await current.close();
      }
    }
    if (homeDir !== undefined) {
      await removeDirectory(homeDir);
      homeDir = undefined;
    }
  });

  async function boot(): Promise<TestClient> {
    homeDir = await mkdtemp(join(tmpdir(), 'acp-builtin-'));
    model = createFakeModel();
    await model.listen();
    await writeKimiConfig(homeDir, fakeModelConfig(model, { type: 'openai' }));
    client = await createTestClient({ homeDir });
    await client.send('initialize', { protocolVersion: 1, clientCapabilities: {} });
    return client;
  }

  async function newSession(c: TestClient): Promise<string> {
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    return created.sessionId;
  }

  async function runSlash(
    c: TestClient,
    sessionId: string,
    text: string,
  ): Promise<{ chunk: string; stopReason: string }> {
    const before = c.sessionUpdates().length;
    const result = (await c.send('session/prompt', {
      sessionId,
      prompt: [{ type: 'text', text }],
    })) as { stopReason: string };
    type Update = { sessionUpdate?: string; content?: { text?: string } };
    const chunk = c
      .sessionUpdates()
      .slice(before)
      .map((m) => (m.params as { update?: Update }).update)
      .find((u) => u?.sessionUpdate === 'agent_message_chunk');
    expect(chunk).toBeDefined();
    return { chunk: chunk?.content?.text ?? '', stopReason: result.stopReason };
  }

  it('/usage answers with the context token usage and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/usage');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('Context: 0 / 262144 tokens');
    expect(chunk).toContain('no LLM calls yet');
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/status answers with the session summary and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/status');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain(`Session: ${sessionId}`);
    expect(chunk).toContain(`Model: ${FAKE_PROVIDER_DEFAULTS.alias}`);
    expect(chunk).toContain('Mode: default');
    expect(chunk).toContain(`Working directory: ${slashPathOf(homeDir!)}`);
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/help lists every advertised builtin command and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/help');
    expect(stopReason).toBe('end_turn');
    for (const name of ['compact', 'status', 'usage', 'mcp', 'tasks', 'help']) {
      expect(chunk).toContain(`/${name}`);
    }
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/tasks answers with the empty background-task list and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/tasks');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('No background tasks.');
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/mcp lists the session MCP servers and never calls the model', async () => {
    const c = await boot();
    const created = (await c.send('session/new', {
      cwd: homeDir,
      mcpServers: [
        {
          type: 'http',
          name: 'mock',
          url: 'http://127.0.0.1:1/mcp',
          headers: [{ name: 'X-Test-Fixture', value: 'example' }],
        },
      ],
    })) as { sessionId: string };
    await c.waitForSessionUpdate('available_commands_update', 10_000);

    const { chunk, stopReason } = await runSlash(c, created.sessionId, '/mcp');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('MCP servers (1):');
    expect(chunk).toContain('- mock (http):');
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/mcp on a session without servers says so and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/mcp');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('No MCP servers configured for this session.');
    expect(model!.requests().length).toBe(0);
  }, 30_000);

  it('/compact triggers engine compaction (fire-and-forget) after a turn', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    model!.script(say('turn reply'));
    const result = (await c.send('session/prompt', {
      sessionId,
      prompt: [{ type: 'text', text: 'say something' }],
    })) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    model!.script(say('compaction summary'));

    const { chunk, stopReason } = await runSlash(c, sessionId, '/compact');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('Context compaction started');
  }, 30_000);

  it('/compact reports the completion summary as a follow-up agent_message_chunk', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    model!.script(say('turn reply'));
    const result = (await c.send('session/prompt', {
      sessionId,
      prompt: [{ type: 'text', text: 'say something' }],
    })) as { stopReason: string };
    expect(result.stopReason).toBe('end_turn');
    model!.script(say('compaction summary'));

    const { chunk, stopReason } = await runSlash(c, sessionId, '/compact keep it short');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('Context compaction started');

    const completion = await waitForChunk(c, 'Compaction completed.');
    expect(completion).toContain('Messages compacted:');
    expect(completion).toContain('Tokens before:');
    expect(completion).toContain('Tokens after:');
  }, 30_000);

  async function waitForChunk(c: TestClient, needle: string, timeoutMs = 10_000): Promise<string> {
    type Update = { sessionUpdate?: string; content?: { text?: string } };
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      const hit = c
        .sessionUpdates()
        .map((m) => (m.params as { update?: Update }).update)
        .find(
          (u) => u?.sessionUpdate === 'agent_message_chunk' && u.content?.text?.includes(needle),
        );
      if (hit !== undefined) return hit.content?.text ?? '';
      if (Date.now() > deadline) {
        throw new Error(`timed out waiting for an agent_message_chunk containing '${needle}'`);
      }
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
  }

  it('/compact on an empty history surfaces the engine refusal and never calls the model', async () => {
    const c = await boot();
    const sessionId = await newSession(c);

    const { chunk, stopReason } = await runSlash(c, sessionId, '/compact');
    expect(stopReason).toBe('end_turn');
    expect(chunk).toContain('/compact failed:');
    expect(chunk).toContain('No messages to compact');
    expect(model!.requests().length).toBe(0);
  }, 30_000);
});

describe('acp-server terminal reverse-RPC (clientCapabilities.terminal)', () => {
  let homeDir: string | undefined;
  let client: TestClient | undefined;
  let model: FakeModel | undefined;

  afterEach(async () => {
    if (client !== undefined) {
      await client.close();
      client = undefined;
    }
    if (model !== undefined) {
      const current = model;
      model = undefined;
      try {
        current.verify();
      } finally {
        await current.close();
      }
    }
    if (homeDir !== undefined) {
      await removeDirectory(homeDir);
      homeDir = undefined;
    }
  });

  interface FakeTerminal {
    readonly id: string;
    readonly createParams: {
      sessionId?: string;
      command?: string;
      args?: string[];
      env?: Array<{ name: string; value: string }>;
      cwd?: string;
      outputByteLimit?: number;
    };
    output: string;
    exitCode: number;
    killed: boolean;
    released: boolean;
  }

  function fakeTerminalClient(c: TestClient, output: string, exitCode = 0): FakeTerminal[] {
    const terminals: FakeTerminal[] = [];
    let next = 0;
    c.onRequest('terminal/create', (params) => {
      next += 1;
      const terminal: FakeTerminal = {
        id: `term-${String(next)}`,
        createParams: params as FakeTerminal['createParams'],
        output,
        exitCode,
        killed: false,
        released: false,
      };
      terminals.push(terminal);
      return { terminalId: terminal.id };
    });
    c.onRequest('terminal/output', (params) => {
      const t = terminals.find((x) => x.id === (params as { terminalId?: string }).terminalId);
      return {
        output: t?.output ?? '',
        truncated: false,
        exitStatus: { exitCode: t?.exitCode ?? null, signal: null },
      };
    });
    c.onRequest('terminal/wait_for_exit', (params) => {
      const t = terminals.find((x) => x.id === (params as { terminalId?: string }).terminalId);
      return { exitCode: t?.exitCode ?? null, signal: null };
    });
    c.onRequest('terminal/kill', (params) => {
      const t = terminals.find((x) => x.id === (params as { terminalId?: string }).terminalId);
      if (t !== undefined) t.killed = true;
      return {};
    });
    c.onRequest('terminal/release', (params) => {
      const t = terminals.find((x) => x.id === (params as { terminalId?: string }).terminalId);
      if (t !== undefined) t.released = true;
      return {};
    });
    return terminals;
  }

  async function boot(
    clientCapabilities: Record<string, unknown>,
    defaults?: Pick<KimiConfig, 'defaultPermissionMode' | 'hooks'>,
  ): Promise<TestClient> {
    homeDir = await mkdtemp(join(tmpdir(), 'acp-terminal-'));
    model = createFakeModel();
    await model.listen();
    await writeKimiConfig(homeDir, { ...fakeModelConfig(model, { type: 'openai' }), ...defaults });
    client = await createTestClient({ homeDir });
    await client.send('initialize', { protocolVersion: 1, clientCapabilities });
    return client;
  }

  function scriptBashTurn(command: string): void {
    model!.script(call('Bash', { command }, { id: 'call_1' }));
    model!.script(say('done'));
  }

  async function runPrompt(c: TestClient): Promise<{ sessionId: string; stopReason: string }> {
    c.onRequest('session/request_permission', () => ({
      outcome: { outcome: 'selected', optionId: 'approve_once' },
    }));
    const created = (await c.send('session/new', { cwd: homeDir, mcpServers: [] })) as {
      sessionId: string;
    };
    await c.waitForSessionUpdate('available_commands_update', 10_000);
    const result = (await c.send('session/prompt', {
      sessionId: created.sessionId,
      prompt: [{ type: 'text', text: 'run it' }],
    })) as { stopReason: string };
    return { sessionId: created.sessionId, stopReason: result.stopReason };
  }

  type ToolCallUpdate = {
    sessionUpdate?: string;
    status?: string;
    content?: Array<{
      type?: string;
      terminalId?: string;
      path?: string;
      oldText?: string;
      newText?: string;
      content?: { type?: string; text?: string };
    }>;
  };

  const toolCallUpdates = (c: TestClient): ToolCallUpdate[] =>
    c
      .sessionUpdates()
      .map((m) => (m.params as { update?: ToolCallUpdate }).update)
      .filter((u): u is ToolCallUpdate => u?.sessionUpdate === 'tool_call_update');

  it('routes the Bash tool through terminal/* when the client advertises the capability', async () => {
    const c = await boot({ terminal: true });
    const terminals = fakeTerminalClient(c, 'hello_from_terminal\n');
    scriptBashTurn('echo hello_from_terminal');

    const { sessionId, stopReason } = await runPrompt(c);
    expect(stopReason).toBe('end_turn');
    expect(model!.requests().length).toBe(2);

    expect(terminals).toHaveLength(1);
    const t = terminals[0]!;
    expect(t.createParams.sessionId).toBe(sessionId);
    expect(t.createParams.args?.[0]).toBe('-c');
    expect(t.createParams.args?.[1]).toContain('echo hello_from_terminal');
    expect(t.createParams.cwd).toBe(homeDir);
    expect(t.createParams.env).toContainEqual({ name: 'TERM', value: 'dumb' });

    expect(t.released).toBe(true);
    expect(t.killed).toBe(false);

    const updates = toolCallUpdates(c);
    const attached = updates.find((u) => u.content?.[0]?.type === 'terminal');
    expect(attached?.content?.[0]?.terminalId).toBe(t.id);
    const completed = updates.find((u) => u.status === 'completed');
    expect(completed?.content).toEqual([{ type: 'terminal', terminalId: t.id }]);

    expect(model!.requests()[1]?.rawBody).toContain('hello_from_terminal');
  }, 30_000);

  it('attaches the terminal to a command that runs before the editor learns which turn it belongs to', async () => {
    let releaseLaunch!: () => void;
    const launchHeld = new Promise<void>((resolve) => {
      releaseLaunch = resolve;
    });
    const sessions = AcpSession.prototype as unknown as {
      driveLaunch(this: AcpSession, launch: Promise<unknown>): Promise<unknown>;
    };
    const driveLaunch = sessions.driveLaunch;
    const heldLaunch = vi.spyOn(sessions, 'driveLaunch').mockImplementation(function (this: AcpSession, launch) {
      return driveLaunch.call(
        this,
        launch.then(async (launched) => {
          await launchHeld;
          return launched;
        }),
      );
    });
    try {
      const c = await boot({ terminal: true }, { defaultPermissionMode: 'yolo' });
      const terminals = fakeTerminalClient(c, 'hello_from_terminal\n');
      c.onRequest('terminal/wait_for_exit', async () => {
        releaseLaunch();
        await c.waitForSessionUpdate('tool_call', 10_000);
        return { exitCode: 0, signal: null };
      });
      scriptBashTurn('echo hello_from_terminal');

      const { stopReason } = await runPrompt(c);
      expect(stopReason).toBe('end_turn');

      const created = c.received.findIndex((m) => m.method === 'terminal/create');
      const announced = c.received.findIndex(
        (m) =>
          m.method === 'session/update' &&
          (m.params as { update?: { sessionUpdate?: string } }).update?.sessionUpdate === 'tool_call',
      );
      expect(created).toBeGreaterThanOrEqual(0);
      expect(announced).toBeGreaterThan(created);

      const t = terminals[0]!;
      const updates = toolCallUpdates(c);
      const attached = updates.find((u) => u.content?.[0]?.type === 'terminal');
      expect(attached?.content?.[0]?.terminalId).toBe(t.id);
      const completed = updates.find((u) => u.status === 'completed');
      expect(completed?.content).toEqual([{ type: 'terminal', terminalId: t.id }]);
    } finally {
      heldLaunch.mockRestore();
    }
  }, 30_000);

  it('attaches the terminal of a Stop hook continuation that runs Bash before the editor prompt learns its turn', async () => {
    let releaseLaunch!: () => void;
    const launchHeld = new Promise<void>((resolve) => {
      releaseLaunch = resolve;
    });
    const sessions = AcpSession.prototype as unknown as {
      driveLaunch(this: AcpSession, launch: Promise<unknown>): Promise<unknown>;
    };
    const driveLaunch = sessions.driveLaunch;
    const heldLaunch = vi.spyOn(sessions, 'driveLaunch').mockImplementation(function (this: AcpSession, launch) {
      return driveLaunch.call(
        this,
        launch.then(async (launched) => {
          await launchHeld;
          return launched;
        }),
      );
    });
    try {
      const decision = JSON.stringify({
        hookSpecificOutput: { permissionDecision: 'deny', permissionDecisionReason: 'Also list the files.' },
      });
      const stopHook = `node -e "console.log(JSON.stringify(${decision.replaceAll('"', "'")}))"`;
      const c = await boot({ terminal: true }, { defaultPermissionMode: 'yolo', hooks: [{ event: 'Stop', command: stopHook }] });
      const terminals = fakeTerminalClient(c, 'parser.ts\n');
      c.onRequest('terminal/wait_for_exit', async () => {
        releaseLaunch();
        await c.waitForSessionUpdate('tool_call', 10_000);
        return { exitCode: 0, signal: null };
      });
      model!.script(say('The parser reads tokens.'));
      model!.script(reply(say(' Listing the files.'), call('Bash', { command: 'ls' }, { id: 'call_1' })));
      model!.script(say(' I touched parser.ts.'));

      const { stopReason } = await runPrompt(c);
      expect(stopReason).toBe('end_turn');
      const agentText = () =>
        c
          .sessionUpdates()
          .map((m) => (m.params as { update?: { sessionUpdate?: string; content?: { text?: string } } }).update)
          .filter((u) => u?.sessionUpdate === 'agent_message_chunk')
          .map((u) => u?.content?.text ?? '')
          .join('');
      await expect.poll(agentText).toBe('The parser reads tokens. Listing the files. I touched parser.ts.');

      const t = terminals[0]!;
      const updates = toolCallUpdates(c);
      const attached = updates.find((u) => u.content?.[0]?.type === 'terminal');
      expect(attached?.content?.[0]?.terminalId).toBe(t.id);
      const completed = updates.find((u) => u.status === 'completed');
      expect(completed?.content).toEqual([{ type: 'terminal', terminalId: t.id }]);
    } finally {
      heldLaunch.mockRestore();
    }
  }, 30_000);

  it('falls back to local execution when the client does not advertise the capability', async () => {
    const c = await boot({});
    const terminals = fakeTerminalClient(c, 'should_not_be_used\n');
    scriptBashTurn('echo hello_from_bash');

    const { stopReason } = await runPrompt(c);
    expect(stopReason).toBe('end_turn');

    expect(terminals).toHaveLength(0);
    const terminalRpcs = c.received.filter(
      (m) => typeof m.method === 'string' && m.method.startsWith('terminal/'),
    );
    expect(terminalRpcs).toHaveLength(0);

    const completed = toolCallUpdates(c).find((u) => u.status === 'completed');
    const text = completed?.content?.map((entry) => entry.content?.text ?? '').join('\n') ?? '';
    expect(text).toContain('hello_from_bash');
  }, 30_000);

  it('keeps the Edit diff in the completed tool call content', async () => {
    const c = await boot({});
    const path = join(homeDir!, 'note.txt');
    await writeFile(path, 'before\n');
    model!.script(call('Edit', { path, old_string: 'before\n', new_string: 'after\n' }, { id: 'call_edit' }));
    model!.script(say('edited'));

    const { stopReason } = await runPrompt(c);
    expect(stopReason).toBe('end_turn');

    const completed = toolCallUpdates(c).find((u) => u.status === 'completed');
    expect(completed?.content).toEqual([
      { type: 'diff', path, oldText: 'before\n', newText: 'after\n' },
      { type: 'content', content: { type: 'text', text: `Replaced 1 occurrence in ${path}` } },
    ]);
  }, 30_000);
});
