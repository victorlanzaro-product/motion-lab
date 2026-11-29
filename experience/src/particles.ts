export type Particle = { x:number;y:number;vx:number;vy:number;life:number;maxLife:number;hue:number;size:number;active:boolean;seed:number };
export function curlFlow(x:number,y:number,t:number,seed:number) {
  const a=Math.sin(y*17+t*1.3+seed), b=Math.cos(x*15-t*1.1+seed*.7);
  return {x:Math.cos(a*2.1+b)*.09,y:Math.sin(b*2.4-a)*.09};
}
export class ParticlePool {
  readonly items: Particle[];
  private clock=0;
  constructor(readonly capacity = 720) { this.items = Array.from({length:capacity},()=>({x:0,y:0,vx:0,vy:0,life:0,maxLife:1,hue:190,size:2,active:false,seed:0})); }
  emit(x:number,y:number,hue:number,count=1,burst=false) { let added=0; for(const p of this.items){ if(added>=count) break; if(!p.active){const angle=Math.random()*Math.PI*2,speed=burst ? .08+Math.random()*.62 : .025+Math.random()*.1,spread=burst?.035:0;p.x=x+(Math.random()*2-1)*spread;p.y=y+(Math.random()*2-1)*spread;p.vx=Math.cos(angle)*speed;p.vy=Math.sin(angle)*speed;p.life=p.maxLife=1.5+Math.random()*1.5;p.hue=hue;p.size=2+Math.random()*5;p.seed=Math.random()*100;p.active=true;added++;} } return added; }
  attract(x:number,y:number,radius:number,strength:number,dt:number){let count=0;for(const p of this.items){if(!p.active)continue;const dx=x-p.x,dy=y-p.y,d=Math.hypot(dx,dy);if(d>0&&d<radius){const force=strength*(1-d/radius);p.vx+=dx/d*force*dt;p.vy+=dy/d*force*dt;count++;}}return count;}
  update(dt:number) { this.clock+=dt;const drag=Math.pow(.22,dt);for(const p of this.items) if(p.active){const flow=curlFlow(p.x,p.y,this.clock,p.seed);p.vx=(p.vx+flow.x*dt)*drag;p.vy=(p.vy+flow.y*dt)*drag;p.x+=p.vx*dt;p.y+=p.vy*dt;p.life-=dt;if(p.life<=0)p.active=false;} }
  get alive() { return this.items.reduce((n,p)=>n+Number(p.active),0); }
}
