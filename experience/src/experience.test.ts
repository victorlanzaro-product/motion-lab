import { describe,it,expect } from 'vitest';
import contract from '../../docs/sprints/22-experience.contract.json';
import { adaptFrame, mirrored } from './adapter';
import { catmullRom,tubePolygon } from './art';
import { hintVisible,nextScene,motionConfig,QualityGovernor } from './state';
import { ParticlePool,curlFlow } from './particles';
import { canDrawTrail, handIsPinching, JointTracker, LightEasing, makeRing, pinchPoint, ringAt, RibbonTrail, targetLightLevel } from './interactions';
import { debugGestureLabel, INTENTIONAL_GESTURES, isIntentionalGesture } from './gestures';

describe('contract adapter',()=>{
  it('adapts the documented partial body and mirrors display coordinates',()=>{const f=adaptFrame(contract.examples.frame_body_partial);expect(f.body?.['0'].x).toBeCloseTo(.488);expect(f.body?.['15'].x).toBeCloseTo(.299);expect(f.gestures?.[0].name).toBe('arm_raised');});
  it('mirrors helper coordinates and falls back to legacy arm landmarks',()=>{expect(mirrored({x:.7,y:.4}).x).toBeCloseTo(.3);const f=adaptFrame({landmarks:{'11':{x:.61,y:.4,v:.9},'13':{x:.7,y:.5,v:.8},'15':{x:.75,y:.6,v:.75}}});expect(f.body?.['15'].x).toBeCloseTo(.25);expect(f.body?.['16']).toBeUndefined();});
  it('accepts absent body, gestures and guidance fields',()=>{expect(adaptFrame({}).body).toEqual({});expect(adaptFrame(null).gestures).toEqual([]);});
  it('adapts the contract hand example, mirrors each point and tolerates missing hands',()=>{const sample=adaptFrame(contract.hands.frame_example);expect(sample.hands?.[0]).toMatchObject({side:'left',pinch:.12,openness:.4});expect(sample.hands?.[0].points['0'].x).toBeCloseTo(.69);expect(adaptFrame({body:{}}).hands).toBeUndefined();});
});
describe('scene state machine',()=>{
  it('maps screen-left and screen-right swipes through all scenes',()=>{expect(nextScene('Aurora','left')).toBe('Luz');expect(nextScene('Luz','right')).toBe('Aurora');expect(nextScene('Luz','left')).toBe('Pinte no ar');expect(nextScene('Pinte no ar','right')).toBe('Luz');});
});
describe('intentional gesture allowlist',()=>{
  it('keeps only deliberate interaction gestures effect-capable and labels posture in debug',()=>{expect([...INTENTIONAL_GESTURES]).toHaveLength(10);for(const name of ['swipe_left','swipe_right','clap','wave','both_arms_up','open_palm','fist','pinch','point','thumbs_up'])expect(isIntentionalGesture({name})).toBe(true);for(const name of ['arm_raised','arms_crossed','arms_open']){expect(isIntentionalGesture({name})).toBe(false);expect(debugGestureLabel({name})).toContain('postura');}});
});
describe('particles and art geometry',()=>{
  it('bounds pool allocation while allowing a 420-particle burst',()=>{const pool=new ParticlePool(720);expect(pool.emit(.35,.45,190,210,true)).toBe(210);expect(pool.emit(.65,.45,190,210,true)).toBe(210);expect(pool.alive).toBe(420);expect(pool.emit(.5,.5,190,400)).toBe(300);expect(pool.alive).toBe(720);});
  it('recycles expired particles and uses 1.5 to 3 second lives',()=>{const pool=new ParticlePool(2);pool.emit(.5,.5,180,2);expect(pool.items.every(p=>p.maxLife>=1.5&&p.maxLife<=3)).toBe(true);for(const p of pool.items)p.life=.001;pool.update(.01);expect(pool.alive).toBe(0);expect(pool.emit(.5,.5,180,1)).toBe(1);});
  it('attracts nearby live particles toward a pinch point',()=>{const pool=new ParticlePool(1);pool.emit(.4,.5,180,1);const p=pool.items[0];p.x=.4;p.y=.5;p.vx=0;p.vy=0;expect(pool.attract(.5,.5,.2,1,.1)).toBe(1);expect(p.vx).toBeGreaterThan(0);expect(pool.attract(.9,.9,.05,1,.1)).toBe(0);});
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
describe('gesture scenes and body presence',()=>{
  it('animates one chest shockwave outward and releases it after its burst life',()=>{const ring=makeRing(.5,.4,100,1280,720);expect(ringAt(ring,100)).toMatchObject({radius:0,alpha:1,active:true});expect(ringAt(ring,500)).toMatchObject({radius:ring.maxRadius/2,alpha:.5,active:true});expect(ring.maxRadius).toBe(Math.max(1280,720)*.6);expect(ringAt(ring,901).active).toBe(false);});
  it('samples world-space ribbon points, tracks speed width and fades after four seconds',()=>{const trail=new RibbonTrail();trail.sample({x:.1,y:.2},0);trail.sample({x:.2,y:.2},100);expect(trail.samples).toHaveLength(1);expect(trail.samples[0].x).toBeCloseTo(.2);expect(trail.samples[0].width).toBeGreaterThan(9);expect(trail.prune(4201)).toBe(0);});
  it('eases the room brightness toward the average raised-hand height',()=>{const easing=new LightEasing();const high=targetLightLevel([{x:.4,y:.2},{x:.6,y:.3}]);expect(high).toBeGreaterThan(targetLightLevel([{x:.4,y:.75}]));expect(easing.update(high,.1)).toBeGreaterThan(0);expect(easing.value).toBeLessThan(high);for(let i=0;i<30;i++)easing.update(high,.1);expect(easing.value).toBeCloseTo(high,2);});
  it('gates drawing on pinch when hands are available and falls back if absent',()=>{const hand=adaptFrame(contract.hands.frame_example).hands?.[0];expect(handIsPinching(hand)).toBe(true);expect(canDrawTrail(true,hand)).toBe(true);expect(canDrawTrail(true,undefined)).toBe(false);expect(canDrawTrail(false,undefined)).toBe(true);expect(handIsPinching(undefined)).toBe(false);expect(pinchPoint(hand!)?.x).toBeCloseTo(.72);});
  it('fades omitted joints, never extrapolates them, and resets interpolation on reappearance',()=>{const tracker=new JointTracker(),first={'15':{x:.2,y:.4,v:.9}};tracker.update(first,0,150,.5);tracker.update({'15':{x:.4,y:.4,v:.9}},30,150,.5);expect(tracker.points['15'].x).toBeCloseTo(.3);expect(tracker.presentInFrame('15',{})).toBe(false);tracker.update({},100,150);tracker.update({},130,150);expect(tracker.points['15'].v).toBeLessThan(.9);tracker.update({},260,150);expect(tracker.points['15']).toBeUndefined();tracker.update({'15':{x:.9,y:.4,v:.9}},290,150,.5);expect(tracker.points['15'].x).toBeCloseTo(.9);});
  it('breaks the wrist trail at an absent frame so no stale wrist emits a connecting segment',()=>{const tracker=new JointTracker(),trail=new RibbonTrail();tracker.update({'15':{x:.2,y:.4}},0);trail.sample(tracker.points['15'],0);tracker.update({},80);if(!tracker.presentInFrame('15',{}))trail.break();tracker.update({'15':{x:.8,y:.4}},110);trail.sample(tracker.points['15'],110);expect(trail.samples).toHaveLength(0);});
  it('clears pinch interaction when a hand disappears from an available hand frame',()=>{const hand=adaptFrame(contract.hands.frame_example).hands?.[0];expect(handIsPinching(hand)).toBe(true);const absent=adaptFrame({hands:[],hands_status:{available:true}});expect(handIsPinching(absent.hands?.[0])).toBe(false);expect(canDrawTrail(true,absent.hands?.[0])).toBe(false);});
});
