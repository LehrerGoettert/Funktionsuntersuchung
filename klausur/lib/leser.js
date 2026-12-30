// Läuft im Hintergrund auf dem Gerät: findet Schriftzeilen (det) und liest sie (rec). Modelle: PP-OCRv6 small (PaddleOCR/RapidOCR, Apache 2.0)
importScripts('ort.wasm.min.js');
let det,rec,zeichen;
onmessage=async e=>{const {id,was,d}=e.data;try{let r;
 if(was==='start'){ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=d.basis;const o={executionProviders:['wasm'],graphOptimizationLevel:'all'};
  const lade=async f=>{const a=await fetch(d.basis+f);if(!a.ok)throw Error(f);const n=+a.headers.get('content-length')||0,rd=a.body.getReader(),t=[];let s=0;for(;;){const{done,value}=await rd.read();if(done)break;t.push(value);s+=value.length;postMessage({lade:f,s,n})}const b=new Uint8Array(s);let p=0;for(const c of t){b.set(c,p);p+=c.length}return b};
  const [a,b,z]=await Promise.all([lade('schrift-finden.onnx'),lade('schrift-lesen.onnx'),fetch(d.basis+'zeichen.json').then(x=>x.json())]);
  zeichen=z;
  det=await ort.InferenceSession.create(a,o);rec=await ort.InferenceSession.create(b,o);r=true}
 else if(was==='det'){const t=new ort.Tensor('float32',d.x,[1,3,d.h,d.w]),o=await det.run({x:t}),k=o[det.outputNames[0]];r=k.data.slice()}
 else{const t=new ort.Tensor('float32',d.x,[d.n,3,48,d.w]),o=await rec.run({x:t}),k=o[rec.outputNames[0]],[n,T,C]=k.dims,D=k.data;r=[];
  for(let i=0;i<n;i++){let s='',q=0,m=0,vor=-1;for(let j=0;j<T;j++){const b=(i*T+j)*C;let v=-1,c=0;for(let z=0;z<C;z++)if(D[b+z]>v){v=D[b+z];c=z}if(c&&c!==vor){s+=zeichen[c];q+=v;m++}vor=c}r.push([s,m?q/m:0])}}
 postMessage({id,r},r?.buffer?[r.buffer]:[])}catch(x){postMessage({id,f:String(x?.message||x)})}};
