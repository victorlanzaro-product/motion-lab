import { describe,it,expect } from 'vitest';
import contract from '../../docs/sprints/22-experience.contract.json';
import { adaptFrame, mirrored } from './adapter';
import { catmullRom,tubePolygon } from './art';
import { hintVisible,nextScene,motionConfig,QualityGovernor } from './state';
import { ParticlePool,curlFlow } from './particles';

describe('contract adapter',()=>{
  it('adapts the documented partial body and mirrors display coordinates',()=>{const f=adaptFrame(contract.examples.frame_body_partial);expect(f.body?.['0'].x).toBeCloseTo(.488);expect(f.body?.['15'].x).toBeCloseTo(.299);expect(f.gestures?.[0].name).toBe('arm_raised');});
  it('mirrors helper coordinates and falls back to legacy arm landmarks',()=>{expect(mirrored({x:.7,y:.4}).x).toBeCloseTo(.3);const f=adaptFrame({landmarks:{'11':{x:.61,y:.4,v:.9},'13':{x:.7,y:.5,v:.8},'15':{x:.75,y:.6,v:.75}}});expect(f.body?.['15'].x).toBeCloseTo(.25);expect(f.body?.['16']).toBeUndefined();});
  it('accepts absent body, gestures and guidance fields',()=>{expect(adaptFrame({}).body).toEqual({});expect(adaptFrame(null).gestures).toEqual([]);});
});
describe('scene state machine',()=>{
  it('maps screen-left and screen-right swipes through all scenes',()=>{expect(nextScene('Aurora','left')).toBe('Luz');expect(nextScene('Luz','right')).toBe('Aurora');expect(nextScene('Luz','left')).toBe('Pinte no ar');expect(nextScene('Pinte no ar','right')).toBe('Luz');});
});
describe('particles and art geometry',()=>{
  it('bounds pool allocation while allowing a 420-particle burst',()=>{const pool=new ParticlePool(720);expect(pool.emit(.35,.45,190,210,true)).toBe(210);expect(pool.emit(.65,.45,190,210,true)).toBe(210);expect(pool.alive).toBe(420);expect(pool.emit(.5,.5,190,400)).toBe(300);expect(pool.alive).toBe(720);});
  it('recycles expired particles and uses 1.5 to 3 second lives',()=>{const pool=new ParticlePool(2);pool.emit(.5,.5,180,2);expect(pool.items.every(p=>p.maxLife>=1.5&&p.maxLife<=3)).toBe(true);for(const p of pool.items)p.life=.001;pool.update(.01);expect(pool.alive).toBe(0);expect(pool.emit(.5,.5,180,1)).toBe(1);});
  it('produces finite curl-flow vectors and smooth tapered body paths',()=>{const v=curlFlow(.5,.4,1,8),curve=catmullRom([{x:0,y:0},{x:1,y:1},{x:2,y:0}]),smooth=catmullRom(curve,6);expect(Number.isFinite(v.x)&&Number.isFinite(v.y)).toBe(true);expect(curve.length).toBeGreaterThan(3);expect(tubePolygon(curve,14).length).toBe(smooth.length*2);});
});
describe('timing and motion preferences',()=>{
  it('shows calibration only after the delay and never in attract mode',()=>{expect(hintVisible('partial',0,1499,false)).toBe(false);expect(hintVisible('partial',0,1500,false)).toBe(true);expect(hintVisible('partial',0,9000,true)).toBe(false);});
  it('reduces particles and disables flashes when motion is reduced',()=>{expect(motionConfig(true).particleLimit).toBeLessThan(motionConfig(false).particleLimit);expect(motionConfig(true).flashes).toBe(false);expect(motionConfig(true).interpolation).toBeGreaterThan(motionConfig(false).interpolation);});
});
describe('adaptive quality governor',()=>{
  it('drops on frames over 20 ms and restores after sustained frames below 14 ms',()=>{const governor=new QualityGovernor();expect(governor.update(20.1)).toMatchObject({tier:'reduced',particles:440,glow:.55});for(let i=0;i<11;i++)governor.update(13);expect(governor.quality.tier).toBe('reduced');expect(governor.update(13).tier).toBe('high');});
  it('keeps tier steady inside the hysteresis band',()=>{const governor=new QualityGovernor();governor.update(21);governor.update(17);expect(governor.quality.tier).toBe('reduced');});
});
