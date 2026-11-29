import { describe,it,expect } from 'vitest';
import { adaptFrame } from './adapter';
import { hintVisible,nextScene } from './state';
import { ParticlePool } from './particles';

describe('contract adapter',()=>{
 it('accepts the S22 partial body example and mirrors x for display',()=>{const f=adaptFrame({body:{'0':{x:.512,y:.231,v:.99},'15':{x:.701,y:.682,v:.88}},gestures:[{name:'arm_raised'}]});expect(f.body?.['0'].x).toBeCloseTo(.488);expect(f.body?.['15'].x).toBeCloseTo(.299);expect(f.gestures?.[0].name).toBe('arm_raised');});
 it('falls back to legacy arm landmarks and tolerates absent fields',()=>{expect(adaptFrame({landmarks:{'15':{x:.7,y:.4,v:.8}}}).body?.['15'].x).toBeCloseTo(.3);expect(adaptFrame({}).body).toEqual({});});
});
describe('experience state',()=>{
 it('cycles scenes in both directions',()=>{expect(nextScene('Aurora','left')).toBe('Luz');expect(nextScene('Luz','right')).toBe('Aurora');});
 it('shows calibration only after delay and never in attract mode',()=>{expect(hintVisible('partial',0,1499,false)).toBe(false);expect(hintVisible('partial',0,1500,false)).toBe(true);expect(hintVisible('partial',0,9000,true)).toBe(false);});
 it('bounds particle allocation and frees expired slots',()=>{const pool=new ParticlePool(200);expect(pool.emit(.5,.5,200,300)).toBe(200);expect(pool.alive).toBe(200);expect(pool.emit(.5,.5,200,1)).toBe(0);for(const p of pool.items)if(p.active)p.life=.001;pool.update(.01);expect(pool.alive).toBe(0);expect(pool.emit(.5,.5,200,1)).toBe(1);});
});
