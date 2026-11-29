import type { Scene } from './types';
export const SCENES: readonly Scene[] = ['Aurora', 'Pinte no ar', 'Luz'];
export function nextScene(scene: Scene, direction: 'left' | 'right'): Scene {
  const i = SCENES.indexOf(scene);
  return SCENES[(i + (direction === 'right' ? 1 : SCENES.length - 1)) % SCENES.length];
}
export function hintVisible(state: string | undefined, since: number, now: number, attract: boolean): boolean {
  return !attract && state !== undefined && state !== 'ready' && now - since >= 1500;
}
export function motionConfig(reduced: boolean) { return { particleLimit: reduced ? 120 : 720, flashes: !reduced, interpolation: reduced ? 0.45 : 0.28 }; }
export type Quality = { particles: number; glow: number; tier: 'high'|'reduced' };
export class QualityGovernor {
  quality: Quality = { particles: 720, glow: 1, tier: 'high' };
  private fastFrames=0;
  update(frameMs: number): Quality {
    if (frameMs > 20) { this.fastFrames=0;if(this.quality.tier==='high')this.quality={particles:440,glow:.55,tier:'reduced'}; }
    else if(frameMs<14&&this.quality.tier==='reduced'){if(++this.fastFrames>=12){this.quality={particles:720,glow:1,tier:'high'};this.fastFrames=0;}}
    else this.fastFrames=0;
    return this.quality;
  }
}
