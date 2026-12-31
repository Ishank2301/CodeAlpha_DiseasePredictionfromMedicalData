import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const elements = new Map(), replies = []
function find(id) {
  if (!elements.has(id)) elements.set(id, {value:'50', setAttribute(){},addEventListener(key,fn){this[key]=fn}})
  return elements.get(id)
}
const source=fs.readFileSync(new URL('./index.html',import.meta.url),'utf8').split('<script>')[1].split('</script>')[0]
const context=vm.createContext({document:{getElementById:find},AbortSignal,setTimeout,clearTimeout,
  fetch:()=>new Promise(resolve=>replies.push(resolve))})
vm.runInContext(source,context)
const answer=async(percent,ok=true)=>{
 const row={tp:0,tn:1,fp:0,fn:0,test:1,train:2,source:3,percent,precision:null,recall:null,accuracy:1}
 replies.pop()({ok,json:async()=>row})
 await new Promise(resolve=>setImmediate(resolve))
}
find('cut').value='95'
vm.runInContext('load()',context)
await answer(95)
assert.equal(find('prec').textContent,'Undefined')
await answer(50)
assert.equal(find('value').textContent,'95%')
assert.equal(find('tn').textContent,1)
find('reset').click()
await answer(50,false)
assert.equal(find('tn').textContent,'–')
assert.match(find('source').textContent,/unavailable/)
