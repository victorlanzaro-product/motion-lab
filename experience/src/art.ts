import type { Graphics, PointData } from 'pixi.js';

export function hslHex(hue:number,saturation=.9,lightness=.64):number {
  const h=((hue%360)+360)%360/60,c=(1-Math.abs(2*lightness-1))*saturation,x=c*(1-Math.abs(h%2-1)),m=lightness-c/2;
  const rgb=h<1?[c,x,0]:h<2?[x,c,0]:h<3?[0,c,x]:h<4?[0,x,c]:h<5?[x,0,c]:[c,0,x];
  return rgb.reduce((n,v)=>(n<<8)|Math.round((v+m)*255),0);
}

export function catmullRom(input:PointData[],steps=8):PointData[] {
  if(input.length<2)return input;
  const out:PointData[]=[];
  for(let i=0;i<input.length-1;i++){
    const p0=input[Math.max(0,i-1)],p1=input[i],p2=input[i+1],p3=input[Math.min(input.length-1,i+2)];
    for(let j=0;j<steps;j++){const t=j/steps,t2=t*t,t3=t2*t;out.push({x:.5*((2*p1.x)+(-p0.x+p2.x)*t+(2*p0.x-5*p1.x+4*p2.x-p3.x)*t2+(-p0.x+3*p1.x-3*p2.x+p3.x)*t3),y:.5*((2*p1.y)+(-p0.y+p2.y)*t+(2*p0.y-5*p1.y+4*p2.y-p3.y)*t2+(-p0.y+3*p1.y-3*p2.y+p3.y)*t3)});}
  }
  out.push(input[input.length-1]);return out;
}

export function tubePolygon(points:PointData[],width:number,taper=true):PointData[] {
  const smooth=catmullRom(points,6),left:PointData[]=[],right:PointData[]=[];
  for(let i=0;i<smooth.length;i++){const p=smooth[i],before=smooth[Math.max(0,i-1)],after=smooth[Math.min(smooth.length-1,i+1)],dx=after.x-before.x,dy=after.y-before.y,len=Math.hypot(dx,dy)||1;const t=i/Math.max(1,smooth.length-1);const radius=width*(taper ? .45+.55*Math.pow(Math.sin(Math.PI*t),.42) : 1);const nx=-dy/len*radius/2,ny=dx/len*radius/2;left.push({x:p.x+nx,y:p.y+ny});right.push({x:p.x-nx,y:p.y-ny});}
  return [...left,...right.reverse()];
}

export function drawTube(g:Graphics,points:PointData[],width:number,color:number,alpha:number,taper=true) { if(points.length<2)return;g.poly(tubePolygon(points,width,taper)).fill({color,alpha}); }

export function glowOrb(g:Graphics,x:number,y:number,scale=1,color=0x89eaff,alpha=1) {
  g.circle(x,y,23*scale).fill({color,alpha:.035*alpha});
  g.circle(x,y,14*scale).fill({color,alpha:.08*alpha});
  g.circle(x,y,7*scale).fill({color,alpha:.22*alpha});
}
