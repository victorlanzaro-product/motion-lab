import { chromium } from 'playwright';

const browser = await chromium.launch({headless:true,args:['--headless=new','--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist']});
const results=[];
for (const viewport of [{width:1280,height:720},{width:1920,height:1080}]) {
  const page=await browser.newPage({viewport});
  await page.goto('http://127.0.0.1:4173/?mock=1');await page.locator('.brand').waitFor();await page.waitForFunction(()=>document.querySelector('canvas')!==null);await page.waitForTimeout(500);await page.keyboard.press('d');await page.locator('.debug').waitFor();
  const gpu=await page.evaluate(()=>{const canvas=document.querySelector('canvas'),gl=canvas?.getContext('webgl2')??canvas?.getContext('webgl');if(!gl)return 'WebGL unavailable';const ext=gl.getExtension('WEBGL_debug_renderer_info');return ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);});
  let debug='';const burstDeadline=Date.now()+30000;
  while(Date.now()<burstDeadline){debug=await page.evaluate(()=>document.querySelector('.debug')?.textContent??'');if(Number(debug.match(/particles (\d+)/)?.[1]??0)>=400)break;await page.waitForTimeout(100);}
  const samples=[];for(let i=0;i<8;i++){await page.waitForTimeout(500);debug=await page.evaluate(()=>document.querySelector('.debug')?.textContent??'');samples.push(Number(debug.match(/render (\d+) fps/)?.[1]??0));}
  const particleCount=Number(debug.match(/particles (\d+)/)?.[1]??0),fps=Math.round(samples.reduce((a,b)=>a+b,0)/samples.length),metal=/metal|apple|m\d/i.test(gpu);
  results.push({viewport: `${viewport.width}x${viewport.height}`,gpu,metal,fps,particles:particleCount});await page.close();
}
for(const result of results)console.log(`${result.viewport}: ${result.fps} render fps, ${result.particles} particles, GPU=${result.gpu}, Metal=${result.metal}`);
await browser.close();
if(results.some(r=>r.particles<400))process.exitCode=1;
