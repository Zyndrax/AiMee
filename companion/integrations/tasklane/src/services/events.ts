import { EventEmitter } from "node:events";
import type { Task, Project } from "./types.js";

/**
 * Domain events. Any adapter (Discord, dashboard, MCP) that changes data emits here;
 * the bot listens and turns events into channel posts and DM alerts. This is how a task
 * created by Claude through MCP still pings the assignee in Discord.
 */
export interface DomainEvents {
  "task.created": { task: Task; project: Project; actorId: string };
  "task.updated": { task: Task; project: Project; actorId: string; changes: Record<string, { from: unknown; to: unknown }> };
  "task.deleted": { task: Task; project: Project; actorId: string };
  "comment.added": { task: Task; project: Project; actorId: string; body: string };
}

class Bus extends EventEmitter {
  emitEvent<K extends keyof DomainEvents>(name: K, payload: DomainEvents[K]) {
    this.emit(name, payload);
  }
  onEvent<K extends keyof DomainEvents>(name: K, fn: (p: DomainEvents[K]) => void | Promise<void>) {
    this.on(name, (p) => {
      Promise.resolve(fn(p)).catch((e) => console.error(`[events] ${name} handler failed:`, e));
    });
  }
}

export const events = new Bus();
