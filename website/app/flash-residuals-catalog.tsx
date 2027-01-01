import {useState} from 'react';
import {ArrowUpRight} from 'lucide-react';
import {catalog} from './lib/flash-residuals-catalog';
import {FLASH_POST_URL, REPO_FILE} from './lib/links';

function Sketch({index}: {index: number}) {
  const star = (x: number, y: number, angle: number, fill: string) =>
    <g transform={`translate(${x} ${y}) rotate(${angle})`}>
      <path d="M-3-9 Q0-16 3-9 L6-5 12-4 Q15-3 11 1 L8 4 9 10 Q8 13 4 11 L0 9 -6 12 Q-10 13-9 8 L-8 4 -13-2 Q-14-5-9-5 L-5-5 Z" fill={fill}/>
      <path d="M-3 0v1.8 M3 .1V2 M-1.5 4Q0 5.6 1.6 4"/>
    </g>;
  return <svg viewBox="0 0 98 72" aria-hidden="true" fill="none" stroke="#495664" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
    {index === 0 && <>
      <path fill="#c5daeb" d="M9 42Q32 37 56 30L88 43Q88 45 47 59L10 47Z"/>
      <path fill="#f5d4c9" d="M8 32Q30 28 54 20L87 35Q85 37 47 49L8 36Z"/>
      <path fill="#f6f3ef" d="M7 24Q8 21 53 11Q72 17 85 25L47 39Z"/>
      <path d="M24 24Q39 20 52 17 M35 28Q51 25 67 21" stroke="#90a8be"/>
      {star(68, 49, 10, '#ffcf7f')}
    </>}
    {index === 1 && <>
      <path d="M53 43L57 38Q79 50 80 55Q79 60 75 59Z" fill="#b08c73"/>
      <path d="M58 45l4-6 5 4-4 7Z" fill="#f5da91"/>
      <path d="M17 31C13 4 58-3 61 27C65 58 20 61 17 31Z" fill="#e7e0f4"/>
      <path d="M21 31C18 8 54 3 57 27C60 52 25 55 21 31Z" fill="#fcfaf6"/>
      {star(39, 28, -9, '#d4bdea')}
      <path d="M70 7v13M64 14h12M79 23h7M83 20v7" stroke="#ac7680"/>
    </>}
    {index === 2 && <>
      <path d="M14 35l31-2 1 25-31 2Z" fill="#c2d8e8"/>
      <path d="M49 34q16 0 29 2l-2 25-28-2Z" fill="#f2d0cb"/>
      <path d="M29 6l32 2-2 22-30-1Z" fill="#ffe5a7"/>
      <path d="M25 47h10 M30 42v10 M57 43l10 10 M57 53l10-10"/>
      {star(45, 17, 7, '#fff5cd')}
    </>}
  </svg>;
}

export default function ResidualCatalog() {
  const [section, setSection] = useState(0);
  const [name, setName] = useState('ReZero');
  const shelf = catalog[section];
  const items = shelf.groups.flatMap(group => group.items);
  const entry = items.find(item => item.name === name) ?? items[0];
  const select = (index: number) => {
    setSection(index);
    setName(catalog[index].groups[0].items[0].name);
  };
  return <section className="fr-booklet" aria-label="Explore the Flash Residuals library">
    <div className="fr-shelves" role="group" aria-label="Library sections">
      {catalog.map(({name, groups}, i) =>
        <button key={name} aria-pressed={i === section} onClick={() => select(i)}>
          <Sketch index={i}/>
          <span><b>{groups.reduce((n, group) => n + group.items.length, 0)}</b>{name}</span>
          <svg className="fr-pencil" aria-hidden="true" viewBox="0 0 260 12" preserveAspectRatio="none">
            <path pathLength="1" d="M4 7 Q105 -1 255 5 Q199 4 86 10"/>
          </svg>
        </button>)}
    </div>
    <div className="fr-notebook">
      <div>
        <p className="eyebrow">01 &nbsp; / &nbsp; PYTORCH LIBRARY</p>
        <h2>{['What should the next layer see?', 'What could you change?', 'Which steps can you combine?'][section]}</h2>
        <label className="fr-mobile-catalog">
          {section === 2 ? 'Select a component' : 'Select a design'}
          <select value={entry.name} onChange={event => setName(event.target.value)}>
            {shelf.groups.map(group => <optgroup label={group.label} key={group.label}>
              {group.items.map(item => <option key={item.name}>{item.name}</option>)}
            </optgroup>)}
          </select>
        </label>
        {shelf.groups.map(group => <div className="fr-shelf" key={group.label} role="group" aria-label={group.label}>
          <p>{group.label}</p>
          {group.items.map(item => <button key={item.name} aria-pressed={item === entry} onClick={() => setName(item.name)}>
            {item.name}
          </button>)}
        </div>)}
      </div>
      <div className="fr-sheet" aria-live="polite" aria-atomic="true">
        <div key={entry.name}>
          <h3>{entry.name}</h3>
          <p>{entry.description}</p>
          <pre><code><span>from</span> {entry.module} <span>import</span> {entry.api}</code></pre>
          <p>{entry.experiment}</p>
        </div>
        <a href={REPO_FILE + 'flash_residuals/' + entry.file}>View implementation <ArrowUpRight size={15}/></a>
      </div>
    </div>
    <div className="fr-reading">
      <a href={FLASH_POST_URL + '#methods'}>Compare designs <ArrowUpRight size={15}/></a>
      <a href={FLASH_POST_URL + '#operators'}>Browse 37 groups of operators &amp; tools <ArrowUpRight size={15}/></a>
      <a href={FLASH_POST_URL + '#scaling'}>Explore depth and width <ArrowUpRight size={15}/></a>
    </div>
  </section>;
}
