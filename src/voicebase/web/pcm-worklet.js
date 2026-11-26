class PCMProcessor extends AudioWorkletProcessor {
  constructor() { super(); this.accum=[]; this.position=0; this.tail=0; this.first=true; }
  process(inputs) {
    const input=inputs[0]?.[0]; if (!input) return true;
    const ratio=sampleRate/16000;
    const values=new Float32Array(input.length+1); values[0]=this.tail; values.set(input,1);
    if(this.first){this.position=1;this.first=false;}
    while(this.position<values.length-1){
      const i=Math.floor(this.position), f=this.position-i;
      this.accum.push(values[i]*(1-f)+values[i+1]*f); this.position+=ratio;
      if(this.accum.length===1600){const pcm=new Float32Array(this.accum);this.port.postMessage(pcm,[pcm.buffer]);this.accum=[];}
    }
    this.position-=input.length;this.tail=input[input.length-1];return true;
  }
}
registerProcessor('voicebase-pcm',PCMProcessor);
