import type { Frame, Point } from './types';

export function adaptFrame(input: unknown): Frame {
  if (!input || typeof input !== 'object') return { body: {}, gestures: [] };
  const f = input as Record<string, unknown>;
  const source = (f.body && typeof f.body === 'object' ? f.body : f.landmarks) as Record<string, Point> | undefined;
  const body: Record<string, Point> = {};
  for (const [key, p] of Object.entries(source ?? {})) {
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) body[key] = { ...p, x: 1 - p.x };
  }
  return { ...f, body, gestures: Array.isArray(f.gestures) ? f.gestures as Frame['gestures'] : [], guidance: f.guidance as Frame['guidance'] };
}

export function mirrored(point: Point): Point { return { ...point, x: 1 - point.x }; }
