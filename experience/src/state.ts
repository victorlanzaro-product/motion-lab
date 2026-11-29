import type { Scene } from './types';
export const SCENES: readonly Scene[] = ['Aurora', 'Pinte no ar', 'Luz'];
export function nextScene(scene: Scene, direction: 'left' | 'right'): Scene {
  const i = SCENES.indexOf(scene);
  return SCENES[(i + (direction === 'right' ? 1 : SCENES.length - 1)) % SCENES.length];
}
export function hintVisible(state: string | undefined, since: number, now: number, attract: boolean): boolean {
  return !attract && state !== undefined && state !== 'ready' && now - since >= 1500;
}
export function motionConfig(reduced: boolean) { return { particleLimit: reduced ? 60 : 320, flashes: !reduced, interpolation: reduced ? 0.45 : 0.28 }; }
