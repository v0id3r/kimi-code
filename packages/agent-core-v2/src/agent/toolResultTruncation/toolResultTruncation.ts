import { createDecorator, type ServiceIdentifier } from '#/_base/di/instantiation';
import type { ExecutableToolResult } from '#/tool/toolContract';

export interface ToolResultTruncationInput<
  T extends ExecutableToolResult = ExecutableToolResult,
> {
  readonly toolName: string;
  readonly toolCallId: string;
  readonly result: T;
}

export interface IAgentToolResultTruncationService {
  readonly _serviceBrand: undefined;

  truncateForModel<T extends ExecutableToolResult>(
    input: ToolResultTruncationInput<T>,
  ): Promise<T>;

  isSpillFilePath(path: string): boolean;

  saveToolResult(
    toolName: string,
    toolCallId: string,
    text: string,
    onError?: (error: unknown, path: string) => void,
  ): Promise<{ readonly outputPath: string; readonly preservedChars: number } | undefined>;

  isWireJournalPath(path: string): boolean;
}

export const IAgentToolResultTruncationService: ServiceIdentifier<
  IAgentToolResultTruncationService
> = createDecorator<IAgentToolResultTruncationService>('agentToolResultTruncationService');
