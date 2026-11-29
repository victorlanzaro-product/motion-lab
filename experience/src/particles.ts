export type Particle = { x:number;y:number;vx:number;vy:number;life:number;maxLife:number;hue:number;size:number;active:boolean;seed:number };
export function curlFlow(x:number,y:number,t:number,seed:number) {
  const a=Math.sin(y*17+t*1.3+seed), b=Math.cos(x*15-t*1.1+seed*.7);
  return {x:Math.cos(a*2.1+b)*.09,y:Math.sin(b*2.4-a)*.09};
}
export class ParticlePool {
  readonly items: Particle[];
  private clock=0;
  constructor(readonly capacity = 720) { this.items = Array.from({length:capacity},()=>({x:0,y:0,vx:0,vy:0,life:0,maxLife:1,hue:190,size:2,active:false,seed:0})); }
  emit(x:number,y:number,hue:number,count=1,burst=false) { let added=0; for(const p of this.items){ if(added>=count) break; if(!p.active){const angle=Math.random()*Math.PI*2,speed=burst ? .16+Math.random()*.3 : .025+Math.random()*.1;p.x=x;p.y=y;p.vx=Math.cos(angle)*speed;p.vy=Math.sin(angle)*speed;p.life=p.maxLife=1.5+Math.random()*1.5;p.hue=hue;p.size=2+Math.random()*5;p.seed=Math.random()*100;p.active=true;added++;} } return added; }
  update(dt:number) { this.clock+=dt;for(const p of this.items) if(p.active){const flow=curlFlow(p.x,p.y,this.clock,p.seed);p.vx=(p.vx+flow.x*dt)*.992;p.vy=(p.vy+flow.y*dt)*.992;p.x+=p.vx*dt;p.y+=p.vy*dt;p.life-=dt;if(p.life<=0)p.active=false;} }
  get alive() { return this.items.reduce((n,p)=>n+Number(p.active),0); }
}
