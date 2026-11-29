export type Point = { x: number; y: number; v?: number };
export type Gesture = { name: string; side?: string | null; frame_index?: number };
export type Guidance = { state?: 'no_body' | 'partial' | 'too_far' | 'too_close' | 'ready'; stable?: boolean };
export type Hand = { side: 'left'|'right'; score?: number; points: Record<string,Point>; pinch?: number; openness?: number };
export type Frame = { image?: { format?: string; base64?: string; width?: number; height?: number }; body?: Record<string, Point>; landmarks?: Record<string, Point>; hands?: Hand[]; hands_status?: {available?:boolean;reason?:string|null}; gestures?: Gesture[]; guidance?: Guidance; fps?: number };
export type Scene = 'Aurora' | 'Pinte no ar' | 'Luz';
export const CONNECTIONS: ReadonlyArray<readonly [number, number]> = [[11,12],[11,13],[13,15],[12,14],[14,16],[15,17],[15,19],[15,21],[16,18],[16,20],[16,22],[11,23],[12,24],[23,24],[23,25],[25,27],[27,29],[27,31],[24,26],[26,28],[28,30],[28,32]];
