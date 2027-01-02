import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import cover from '../../website/public/brand/social-preview.jpg';

export const onRequest = defineRouteMiddleware(({ locals, site }) => {
  const { head, id, locale, lang, siteTitle, entry } = locals.starlightRoute;
  if (id === '404') return;

  const chinese = lang === 'zh-CN';
  const home = id === (locale ?? '');

  // Keep direct links to original run notes clear as the leaderboard evolves.
  if (/(^|\/)results\/runs(\/|$)/.test(id) && !entry.data.banner) {
    const scoring = id.endsWith('/runs') ? '../scoring/' : '../../scoring/';
    entry.data.banner = {
      content: chinese
        ? `历史记录中的名次与计分规则以当时为准，CORE 为等权分数。<a href="${scoring}">查看主榜 Final BPB 与加权 CORE-22 的计分方式</a>`
        : `These historical notes use the rankings at publication and equal-weight CORE. <a href="${scoring}">How the board uses Final BPB and weighted CORE-22</a>`,
    };
  }
  const docsTitle = chinese ? `${siteTitle} 文档` : `${siteTitle} Docs`;
  const title = home ? docsTitle : `${entry.data.title} · ${siteTitle}`;
  const image = new URL(cover.src, site).href;
  const alt = chinese
    ? '淡彩星空下的水彩天文台和 NextTransformer 标题'
    : 'NextTransformer above a watercolor observatory under a pastel sky.';

  // Keep Starlight's canonical URL, localized description and large-image card.
  const og = (property: string) => head.find(tag => tag.attrs?.property === property)?.attrs;
  const ogTitle = og('og:title');
  const ogType = og('og:type');
  if (ogTitle) ogTitle.content = title;
  if (home && ogType) ogType.content = 'website';

  head.push(
    { tag: 'meta', attrs: { property: 'og:image', content: image } },
    { tag: 'meta', attrs: { property: 'og:image:type', content: 'image/jpeg' } },
    { tag: 'meta', attrs: { property: 'og:image:width', content: String(cover.width) } },
    { tag: 'meta', attrs: { property: 'og:image:height', content: String(cover.height) } },
    { tag: 'meta', attrs: { property: 'og:image:alt', content: alt } },
    { tag: 'meta', attrs: { name: 'twitter:title', content: title } },
    { tag: 'meta', attrs: { name: 'twitter:description', content: og('og:description')?.content } },
    { tag: 'meta', attrs: { name: 'twitter:image', content: image } },
    { tag: 'meta', attrs: { name: 'twitter:image:alt', content: alt } },
  );
});
