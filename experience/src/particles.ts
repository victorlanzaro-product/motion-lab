export type Particle = { x:number;y:number;vx:number;vy:number;life:number;maxLife:number;hue:number;size:number;active:boolean };
export class ParticlePool {
  readonly items: Particle[];
  constructor(readonly capacity = 320) { this.items = Array.from({length:capacity},()=>({x:0,y:0,vx:0,vy:0,life:0,maxLife:1,hue:190,size:2,active:false})); }
  emit(x:number,y:number,hue:number,count=1) { let added=0; for(const p of this.items){ if(added>=count) break; if(!p.active){p.x=x;p.y=y;p.vx=(Math.random()-.5)*.006;p.vy=(Math.random()-.5)*.006;p.life=p.maxLife=.7+Math.random()*1.1;p.hue=hue;p.size=1+Math.random()*3;p.active=true;added++;} } return added; }
  update(dt:number) { for(const p of this.items) if(p.active){p.x+=p.vx*dt;p.y+=p.vy*dt;p.life-=dt;if(p.life<=0)p.active=false;} }
  get alive() { return this.items.reduce((n,p)=>n+Number(p.active),0); }
}
