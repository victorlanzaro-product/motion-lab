import type { Point, Hand } from './types';

export type Ring = {x:number;y:number;startedAt:number;duration:number;maxRadius:number};
export type RingFrame = {radius:number;alpha:number;active:boolean};
export function ringAt(ring:Ring,now:number):RingFrame {
  const progress=Math.max(0,Math.min(1,(now-ring.startedAt)/ring.duration));
  return {radius:progress*ring.maxRadius,alpha:1-progress,active:now-ring.startedAt<ring.duration};
}
export function makeRing(x:number,y:number,now:number,width:number,height:number):Ring {
  return {x,y,startedAt:now,duration:800,maxRadius:Math.max(width,height)*.6};
}

export class LightEasing {
  value=0;
  constructor(readonly tau=.36){}
  update(target:number,dt:number){const amount=1-Math.exp(-Math.max(0,dt)/this.tau);this.value+=(Math.max(0,Math.min(1,target))-this.value)*amount;return this.value;}
}
export function targetLightLevel(wrists:Point[]):number {
  if(!wrists.length)return 0;
  const average=wrists.reduce((sum,p)=>sum+p.y,0)/wrists.length;
  return Math.max(0,Math.min(1,(.82-average)/.58));
}

export function handIsPinching(hand:Hand|undefined,threshold=.35):boolean { return hand!==undefined&&typeof hand.pinch==='number'&&hand.pinch<threshold; }
export function canDrawTrail(handsAvailable:boolean,hand:Hand|undefined):boolean { return !handsAvailable||handIsPinching(hand); }
export function pinchPoint(hand:Hand):Point|undefined {
  const thumb=hand.points['4'],index=hand.points['8'];
  if(thumb&&index)return {x:(thumb.x+index.x)/2,y:(thumb.y+index.y)/2};
  return hand.points['0'];
}

export type TrailSample=Point&{at:number;width:number;speed:number};
export class RibbonTrail {
  private previous:Point|undefined;
  private previousAt:number|undefined;
  readonly samples:TrailSample[]=[];
  constructor(readonly lifetime=4000){}
  sample(point:Point,at:number,drawing=true){
    const prev=this.previous,prevAt=this.previousAt;if(drawing&&prev&&prevAt!==undefined){const dt=Math.max(.001,(at-prevAt)/1000),speed=Math.hypot(point.x-prev.x,point.y-prev.y)/dt;this.samples.push({x:point.x,y:point.y,at,width:9+Math.min(14,speed*13),speed});}
    this.previous={x:point.x,y:point.y};this.previousAt=at;this.prune(at);return this.samples.length;
  }
  break(){this.previous=undefined;this.previousAt=undefined;}
  clear(){this.break();this.samples.length=0;}
  prune(now:number){while(this.samples.length&&now-this.samples[0].at>this.lifetime)this.samples.shift();return this.samples.length;}
}

export class JointTracker {
  readonly points:Record<string,Point>={};
  private missingSince:Record<string,number>={};
  update(incoming:Record<string,Point>,now:number,fadeMs=150,blend=.28){
    for(const [key,p] of Object.entries(incoming)){
      const old=this.points[key];
      if(old&&!Object.hasOwn(this.missingSince,key))this.points[key]={x:old.x+(p.x-old.x)*blend,y:old.y+(p.y-old.y)*blend,v:p.v};
      else this.points[key]={...p};
      delete this.missingSince[key];
    }
    for(const key of Object.keys(this.points))if(!Object.hasOwn(incoming,key)){
      if(!Object.hasOwn(this.missingSince,key))this.missingSince[key]=now;
      const age=now-this.missingSince[key];
      if(age>=fadeMs){delete this.points[key];delete this.missingSince[key];}
      else {const p=this.points[key];this.points[key]={...p,v:(p.v??1)*(1-age/fadeMs)};}
    }
    return this.points;
  }
  presentInFrame(key:string,incoming:Record<string,Point>){return Object.hasOwn(incoming,key);}
}
