'use strict';
const $ = id => document.getElementById(id);
const token = location.hash.slice(1);
const gib = bytes => bytes > 0 ? Number((bytes / 2 ** 30).toFixed(1)) + ' GiB' : 'Unknown';
const transfer = n => n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : Math.ceil(n / 1e6) + ' MB';
const threads = (n, cpu = '') => n + cpu + (n === 1 ? ' thread' : ' threads');
let plan, stage, finished = false, poll, version = 0;
let historyTurns = [], generation;

async function api(path, data, signal) {
  const res = await fetch('/api/' + path, {
    method: data ? 'POST' : 'GET',
    headers: {'X-Lab-Token': token, 'Content-Type': 'application/json'},
    body: data ? JSON.stringify(data) : undefined, signal
  });
  if (!res.ok) throw new Error((await res.text()).trim());
  return path === 'chat' ? res : res.json();
}

function showError(text) {
  $('error').hidden = !text;
  $('error').textContent = text || '';
}

function setup(p) {
  const h = p.hardware;
  const os = {linux:'Linux', darwin:'macOS', windows:'Windows'}[h.system] || h.system;
  const cpu = h.machine === 'amd64' ? 'x64' : h.machine;
  $('panel').hidden = false;
  $('subtitle').textContent = p.model ? 'We checked your hardware and picked a model that fits.' :
    'Check the requirements below, then rescan your computer.';
  $('processor').textContent = threads(h.logicalCPUs, ' CPU') + ' · ' + os + ' ' + cpu;
  $('processor').title = h.cpuName;
  $('ram').textContent = gib(h.availableRAM) + ' available of ' + gib(h.totalRAM);
  $('ram').title = (h.notes || []).join(' ');
  $('bar').max = Math.max(1, h.totalRAM);
  $('bar').value = Math.max(0, h.availableRAM);
  $('diskFree').textContent = gib(h.freeDisk) + ' free';
  $('name').textContent = p.name || 'Setup paused';
  $('reason').textContent = p.reason;
  $('specs').textContent = p.model ? [threads(p.threads),p.context.toLocaleString('en-US') + ' tokens','Q4_K_M'].join('  ·  ') : '';
  $('start').querySelector('span').textContent = !p.model ? 'Rescan computer' :
    p.download ? 'Download & start chat' : 'Start chat';
  $('actionIcon').setAttribute('href', !p.model ? '#refresh' : p.download ? '#download' : '#bubble');
  $('note').textContent = !p.model ? '' : p.download ?
    transfer(p.download) + ' download · Works offline after setup' : 'Saved locally · Works offline';
}

function render(s) {
  const ready = s.stage === 'ready';
  const busy = !['idle','error','ready'].includes(s.stage);
  const entering = ready && stage !== s.stage;
  if (!ready && stage === 'ready') clearChat();
  if (!ready || entering) showError(s.error);
  stage = s.stage;
  plan = s.plan;
  $('setup').hidden = ready;
  $('chat').hidden = !ready;
  if (ready) {
    $('activeModel').textContent = plan.name;
    if (entering) $('prompt').focus();
    return;
  }
  setup(plan);
  $('action').hidden = busy;
  $('working').hidden = !busy;
  $('scan').disabled = busy;
  $('cancel').disabled = stage === 'stopping';
  const operation = {download:'Downloading',verify:'Verifying',prepare:'Preparing',load:'Unpacking',engine:'Starting',stopping:'Stopping'};
  if (busy) {
    let text = operation[stage] + ' ' + (s.label || '');
    if (s.total && stage !== 'prepare') {
      $('progress').max = s.total;
      $('progress').value = s.done || 0;
      text += ' · ' + Math.floor(100 * (s.done || 0) / s.total) + '%';
    } else $('progress').removeAttribute('value');
    const phase = $('phase');
    if (phase.textContent !== text) phase.textContent = text;
    $('elapsed').textContent = s.engineSeconds ? ' · ' + s.engineSeconds + ' s' : '';
  }
}

async function control(action = 'status', data) {
  clearTimeout(poll);
  const id = ++version;
  if (action !== 'status') {
    $('start').disabled = $('scan').disabled = true;
    showError('');
  }
  try {
    const result = await api(action, data);
    if (id !== version) return;
    if (action === 'quit') {
      finished = true;
      clearChat();
      $('setup').hidden = $('chat').hidden = $('quit').hidden = true;
      $('closed').hidden = false;
      return;
    }
    $('start').disabled = false;
    render(result);
  } catch (e) {
    if (id !== version) return;
    $('start').disabled = $('scan').disabled = false;
    showError(e instanceof TypeError ? 'Lost contact with the app. Reopen Local Model Lab to reconnect.' : e.message);
    if (!stage) $('subtitle').textContent = 'Could not connect to the launcher.';
  } finally {
    if (id === version && !finished && token) {
      poll = setTimeout(() => control(), ['idle','ready','error'].includes(stage) ? 10000 : 450);
    }
  }
}

$('scan').onclick = () => control('scan', {});
$('start').onclick = () => plan.model ? control('start',{model:plan.model,download:plan.download}) : control('scan',{});
$('cancel').onclick = $('unload').onclick = () => control('stop',{});
$('quit').onclick = () => control('quit',{});
$('reset').onclick = () => { clearChat(); $('prompt').focus(); };

function composing(active) {
  $('prompt').disabled = active;
  $('send').setAttribute('aria-label',active ? 'Stop response' : 'Send message');
  $('send').querySelector('use').setAttribute('href',active ? '#stop' : '#arrow');
}

function clearChat() {
  generation?.abort();
  generation = null;
  historyTurns = [];
  $('conversation').replaceChildren();
  $('welcome').hidden = false;
  $('prompt').value = '';
  showError('');
  composing(false);
}

function turn(role, text) {
  const row = document.createElement('div');
  row.className = 'turn ' + role;
  const title = document.createElement('strong');
  title.textContent = role === 'assistant' ? plan.name : 'You';
  const body = document.createElement('span');
  body.textContent = text;
  row.append(title,body);
  $('conversation').append(row);
  $('conversation').scrollTop = $('conversation').scrollHeight;
  return body;
}

// A network chunk can split an event or even a single UTF-8 character.
async function stream(res, append) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let rest = '', truncated = false;
  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) throw new Error('The response ended early. Try sending the message again.');
    const lines = (rest + decoder.decode(chunk.value,{stream:true})).split('\n');
    rest = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') return truncated;
      const item = JSON.parse(data).choices?.[0];
      if (item?.finish_reason === 'length') truncated = true;
      if (item?.delta?.content) append(item.delta.content);
    }
  }
}

$('prompt').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};

$('composer').onsubmit = async event => {
  event.preventDefault();
  if (generation) {generation.abort();return;}
  const prompt = $('prompt').value.trim();
  if (!prompt || stage !== 'ready') return;
  showError('');
  $('welcome').hidden = true;
  $('prompt').value = '';
  const job = generation = new AbortController();
  composing(true);
  const input = turn('user',prompt);
  const answer = turn('assistant','Thinking…');
  const user = {role:'user',content:prompt};
  let text = '';
  try {
    const res = await api('chat',{messages:[...historyTurns,user]},job.signal);
    const truncated = await stream(res,part => {
      const log = $('conversation');
      const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
      text += part;
      answer.textContent = text;
      if (atBottom) log.scrollTop = log.scrollHeight;
    });
    if (generation !== job) return;
    if (!text.trim()) throw new Error('No text returned. Try a shorter question.');
    historyTurns.push(user,{role:'assistant',content:text});
    if (truncated) showError('Answer limit reached. Ask for a shorter response.');
  } catch (e) {
    if (generation !== job) return;
    if (text.trim()) {
      historyTurns.push(user,{role:'assistant',content:text});
    } else {
      input.parentElement.remove();
      answer.parentElement.remove();
      $('prompt').value = prompt;
      $('welcome').hidden = historyTurns.length !== 0;
    }
    if (!job.signal.aborted) showError(e.message);
  } finally {
    if (generation === job) {
      generation = null;
      composing(false);
      $('prompt').focus();
    }
  }
};
control();
