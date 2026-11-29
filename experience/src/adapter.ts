import type { Frame, Point } from './types';

export function adaptFrame(input: unknown): Frame {
  if (!input || typeof input !== 'object') return { body: {}, gestures: [] };
  const f = input as Record<string, unknown>;
  const source = (f.body && typeof f.body === 'object' ? f.body : f.landmarks) as Record<string, Point> | undefined;
  const body: Record<string, Point> = {};
  for (const [key, p] of Object.entries(source ?? {})) {
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) body[key] = { ...p, x: 1 - p.x };
  }
  const hands=Array.isArray(f.hands)?f.hands.map((hand)=>{if(!hand||typeof hand!=='object')return null;const h=hand as Record<string,unknown>,points=h.points&&typeof h.points==='object'?h.points as Record<string,Point>:{};const mirroredPoints:Record<string,Point>={};for(const [key,p] of Object.entries(points))if(p&&Number.isFinite(p.x)&&Number.isFinite(p.y))mirroredPoints[key]={...p,x:1-p.x};return {side:(h.side==='left'||h.side==='right'?h.side:'left') as 'left'|'right',points:mirroredPoints,score:Number.isFinite(h.score)?h.score as number:undefined,pinch:Number.isFinite(h.pinch)?h.pinch as number:undefined,openness:Number.isFinite(h.openness)?h.openness as number:undefined};}).filter((h)=>h!==null):undefined;
  return { ...f, body, hands, gestures: Array.isArray(f.gestures) ? f.gestures as Frame['gestures'] : [], guidance: f.guidance as Frame['guidance'] };
}

export function mirrored(point: Point): Point { return { ...point, x: 1 - point.x }; }
