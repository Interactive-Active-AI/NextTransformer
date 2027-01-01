// Every external address the site links to.
export const REPO_URL = 'https://github.com/Interactive-Active-AI/NextTransformer';
export const BLOG_URL = 'https://interactive-active-ai.github.io/NextT-Blogs/';
export const REPO_API = 'https://api.github.com/repos/Interactive-Active-AI/NextTransformer';
export const REPO_FILE = REPO_URL+'/blob/main/';
export const DISCUSSIONS_URL = REPO_URL+'/discussions';
export const GYM_URL = REPO_FILE+'gym/README.md';
export const FLASH_POST_URL = BLOG_URL+'flash-residuals/';
export const ARENA_POST_URL = BLOG_URL+'arena-v2/';
export const ARENA_TRACE_URL = ARENA_POST_URL+'trace/';

// Only the sessions covered by Inside Arena v2 have a replay in this viewer.
export const ARENA_SESSION_TRACES = new Map([
  ['hydra', ARENA_TRACE_URL+'?session=opus'],
  ['ngram-canon-attnres', ARENA_TRACE_URL+'?session=fable'],
  ['canon-depth-lab', ARENA_TRACE_URL+'?session=gpt6'],
]);

export function arenaPublication(entryId: string) {
  const trace = ARENA_SESSION_TRACES.get(entryId);
  if (trace) return {post: ARENA_POST_URL, trace};
  if (entryId === 'attnres-canon') {
    const post = BLOG_URL+'attnres-canon/';
    return {post, trace: post+'trace/'};
  }
}

// Permanent invite to the public #general channel.
export const DISCORD_URL = 'https://discord.gg/k2XPXW6Jz';
export const asset = (path: string) => import.meta.env.BASE_URL+path.replace(/^\//, '');
// The documentation is deployed next to the site, under docs/.
export const docs = (page = '') => asset('docs/'+page);
