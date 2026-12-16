import { IInstantiationService } from '#/_base/di/instantiation';
import { Service } from '#/_base/di/service';
import { IConfigService } from '#/app/config/config';
import { ILogService } from '#/_base/log/log';
import { IEventDispatcher } from '#/state/eventDispatcher';
import { ISessionTokenCountingService } from '#/features/tokenCounting/session/sessionTokenCounting';
import { agentContextOfScope, IAgentScopeContext } from '#/agent/scopeContext/scopeContext';
import { IAgentStateService } from '#/agent/state/agentState';
import { IAgentLoopService } from '#/agent/loop/loop';
import type { Message } from '@moonshot-ai/core/llm/message';
import { IAgentToolResultTruncationService } from '#/agent/toolResultTruncation/toolResultTruncation';
import { persistableToolResultText } from '#/agent/toolResultTruncation/toolResultTruncationService';

import { IAgentMicroCompactionService } from './microCompaction';
import {
  MICRO_COMPACTION_SECTION,
  resolveMicroCompactionSettings,
  type MicroCompactionConfig,
  type MicroCompactionSettings,
} from './configSection';
import {
  microCompactionKey,
  MicroCompactionApply,
  type MicroCompactionClearedEntry,
} from './microCompactionOps';
import {
  microCompactionMarker,
  planMicroCompaction,
  projectMicroCompaction,
  selectMicroCompactionCandidates,
} from './microCompactionCore';

export class AgentMicroCompactionService extends Service implements IAgentMicroCompactionService {
  declare readonly _serviceBrand: undefined;

  constructor(
    @IConfigService private readonly configService: IConfigService,
    @IInstantiationService private readonly instantiation: IInstantiationService,
    @ISessionTokenCountingService private readonly tokenCounting: ISessionTokenCountingService,
    @IAgentScopeContext private readonly agent: IAgentScopeContext,
    @IAgentStateService private readonly states: IAgentStateService,
    @IEventDispatcher private readonly dispatcher: IEventDispatcher,
    @IAgentToolResultTruncationService private readonly results: IAgentToolResultTruncationService,
    @ILogService private readonly log: ILogService,
  ) {
    super();
    this.states.contributeState(microCompactionKey);
  }

  private settings(): MicroCompactionSettings | undefined {
    const resolved = resolveMicroCompactionSettings(
      this.configService.get<MicroCompactionConfig>(MICRO_COMPACTION_SECTION),
    );
    return resolved.enabled ? resolved : undefined;
  }

  private clearedEntries(): readonly MicroCompactionClearedEntry[] {
    return this.states.get(microCompactionKey).cleared;
  }

  active(): boolean {
    return this.settings() !== undefined && this.clearedEntries().length > 0;
  }

  projectMessages(messages: readonly Message[]): readonly Message[] {
    const cleared = this.clearedEntries();
    if (cleared.length === 0) return messages;
    const clearedPaths = new Map(cleared.map((entry) => [entry.toolCallId, entry.path]));
    return projectMicroCompaction(messages, clearedPaths);
  }

  async prepareForTurnRequest(now: number = Date.now()): Promise<void> {
    const settings = this.settings();
    if (settings === undefined) return;

    const history = this.instantiation.invokeFunction((accessor) =>
      accessor.get(IAgentLoopService).history(),
    );
    const clearedIds = new Set(this.clearedEntries().map((entry) => entry.toolCallId));
    const candidates = selectMicroCompactionCandidates(
      history,
      (toolCallId) => clearedIds.has(toolCallId),
      settings,
      (message) => this.tokenCounting.estimateMessage(message),
    );
    const lastTurnResponseAt = this.states.get(microCompactionKey).lastTurnResponseAt;
    const cacheIdleMs = lastTurnResponseAt === null ? null : now - lastTurnResponseAt;
    const plan = planMicroCompaction({
      contextTokens: this.tokenCounting.get(agentContextOfScope(this.agent)).size,
      cacheIdleMs,
      settings,
      candidates,
      markerTokens: this.tokenCounting.estimateText(microCompactionMarker('')),
    });
    if (plan.kind === 'skip') return;

    let boundary = 0;
    let freedTokens = 0;
    const entries: MicroCompactionClearedEntry[] = [];
    for (const { index, toolName, toolCallId, tokens } of plan.toClear) {
      const message = history[index];
      if (message?.role !== 'tool') continue;
      const saved = await this.results.saveToolResult(toolName, toolCallId, persistableToolResultText(message.content), (error, path) => {
        this.log.warn('micro_compaction: keeping unsaved tool result in context', {
          agentId: this.agent.agentId, toolCallId, path, error: error instanceof Error ? error.message : String(error),
        });
      });
      if (saved === undefined) continue;
      entries.push({ toolCallId, path: saved.outputPath, tokens });
      boundary = Math.max(boundary, index);
      freedTokens += Math.max(0, tokens - this.tokenCounting.estimateText(microCompactionMarker(saved.outputPath)));
    }
    if (entries.length === 0) return;
    await this.dispatcher.dispatch(
      new MicroCompactionApply({
        agentId: this.agent.agentId,
        reason: plan.reason,
        clearedCount: entries.length,
        freedTokens,
        boundary,
        cleared: entries,
      }),
    );
  }
}
