"""Run with uv run --no-project --with playwright python tests/check_issue_page.py."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def verify_heat(page):
    assert page.locator('#heat .plot polyline').count() == 1
    assert page.locator('#heat .legend').count() == 0
    assert page.evaluate('''() => {
      const ps=[...$('#heat .plot polyline').points], brk=$('#heat .brk');
      const increasing=ps.every((p,i)=>!i||p.x>ps[i-1].x);
      return increasing && ps[0].x===0 && ps.at(-1).x===1000 && brk
        && parseFloat(brk.style.left)===8 && xbreak>14 && Math.abs(ps[xbreak].x-80)<.6;
    }''')
    assert page.evaluate('''() => {
      const live=new Set(records.map(r=>docs[r].day));
      return chartDays[0]===chartDays.find(d=>live.has(d))
        && chartDays.at(-1)===[...chartDays].reverse().find(d=>live.has(d));
    }''')
    assert page.evaluate('''() => {
      const hs=[...main.querySelectorAll('.hits button')].map(b=>b.getBoundingClientRect());
      return hs.every((b,i)=>Math.abs(b.right-(hs[i+1]?.left??b.right))<1||!hs[i+1]);
    }''')
    assert page.evaluate('''() => {
      const daily = Object.fromEntries(days.map(d=>[d,{news:0,weibo:0,bluesky:0}]));
      for(const [ref,d] of Object.entries(docs)){
        if(!d.tags.length || ref.startsWith('comment:'))continue;
        const k=ref.startsWith('news:')?'news':d.platform;
        daily[d.day][k]++;
      }
      const points=$('#heat .plot polyline').points, hits=main.querySelectorAll('.hits button');
      const top=Number([...main.querySelectorAll('.tick span')].at(-1).textContent.replaceAll(',',''));
      return points.length===chartDays.length && hits.length===chartDays.length && chartDays.every((day,i)=>{
        const row=daily[day],total=row.news+row.weibo+row.bluesky;
        const tip=hits[i].dataset.tip;
        return hits[i].dataset.value===day && tip.startsWith(`${day}　合计 ${fmt(total)}　新闻 ${fmt(row.news)}　微博 ${fmt(row.weibo)}　Bluesky ${fmt(row.bluesky)}`)
          && Math.round(top*(1-points[i].y/100))===total;
      });
    }''')
    assert page.evaluate('''() => {
      const boxes=[...main.querySelectorAll('.mark')].map(b=>b.getBoundingClientRect());
      return boxes.length>0&&boxes.length<=7&&boxes.every((b,i)=>boxes.slice(i+1).every(
        a=>a.left>=b.right||a.right<=b.left||a.top>=b.bottom||a.bottom<=b.top));
    }''')
    hit = page.locator('.hits button').nth(45)
    hit.hover()
    assert page.locator('#hover').inner_text() == hit.get_attribute('data-tip')
    assert page.evaluate('''() => {
      const marks=Object.values(D.marks), points=$('#heat .plot polyline').points;
      const posts=records.filter(r=>r.startsWith('post:'));
      if(new Set(marks.map(m=>m.date.slice(0,7))).size!==4 ||
        !['11-12','11-23','12-03'].every(d=>D.marks['2026-'+d]))return false;
      return marks.every(m=>{
        const i=chartDays.indexOf(m.date),guide=main.querySelector(`.guide[data-date="${m.date}"]`);
        const today=posts.filter(r=>docs[r].day===m.date),prev=posts.filter(r=>docs[r].day===days[days.indexOf(m.date)-1]);
        const linked=r=>docs[r].events.includes(m.id);
        return m.total===today.length && m.gain===today.length-prev.length && m.gain>0
          && m.posts===today.filter(linked).length && m.previous===prev.filter(linked).length
          && m.examples.length===2 && m.examples.every(r=>today.includes(r)&&linked(r))
          && m.news.every(r=>news(r)&&docs[r].day===m.date&&linked(r))
          && Math.abs(parseFloat(guide.style.left)*10-points[i].x)<1
          && Math.abs(parseFloat(guide.style.getPropertyValue('--level'))+points[i].y-100)<.1;
      });
    }''')
    for mark in page.locator('.mark').all():
        day = mark.get_attribute('data-value')
        info = page.evaluate('d=>D.marks[d]', day)
        mark.hover()
        assert page.locator('.guide.selected').get_attribute('data-date') == day
        mark.click()
        assert page.locator('dialog h3').first.inner_text() == info['label']
        page.locator('dialog .item').first.click()
        assert page.locator('dialog .body').first.text_content() == page.evaluate(
            'r=>docs[r].text', info['examples'][0])
        page.keyboard.press('Escape')


def verify_timeline(page):
    def check_rail():
        assert page.evaluate('''() => {
          const points=[...main.querySelectorAll('.railPoint')];
          const words=[...main.querySelectorAll('.railPoint b')].map(b=>b.getBoundingClientRect());
          const firsts=view.events.filter(e=>chartDays.includes(e.first));
          let total=0,prev='';
          for(const point of points){
            const [a,b]=point.dataset.value.split('/');
            const group=firsts.filter(e=>e.first>=a&&e.first<=b);
            if(a<=prev||!group.length||group.length!==Number(point.dataset.count)
               || /[0-9]/.test(point.textContent)
               || !group.some(e=>point.dataset.note.endsWith(e.label)&&e.label.includes(point.textContent)))return false;
            total+=group.length;
            prev=b;
          }
          return total===firsts.length && words.every((w,i)=>!i||w.left>=words[i-1].right);
        }''')

    def check_count(n):
        check_rail()
        assert page.evaluate('''n=>{
          const bs=[...main.querySelectorAll('#months button')];
          return bs[0].getAttribute('aria-pressed')==='true' &&
            bs.slice(1).reduce((a,b)=>a+parseInt(b.querySelector('small').textContent.replaceAll(',',''),10),0)===n &&
            bs.every((b,i)=>!i||b.getBoundingClientRect().left>=bs[i-1].getBoundingClientRect().right) &&
            main.querySelectorAll('.dateGroup .entry').length===n && !view.range && !view.date &&
            !main.querySelector('.monthBand,.eventCurve,.hits .selected');
        }''', n)
    check_count(384)
    assert page.evaluate("""railKeyword('误报某公司高管辞职')==='误报' &&
        railKeyword('股东要求高管辞职')!=='辞职'""")
    assert page.locator('.railPoint b').count() >= 2
    dot = page.locator('.railPoint').first
    dot.hover()
    assert page.locator('#railNote').inner_text() == dot.get_attribute('data-note')
    dot.click()
    assert page.locator('.dateGroup .entry').count() == int(dot.get_attribute('data-count'))
    assert page.evaluate('!view.range && chartDays.length===101 && !!$(".railDay")')
    dot.click()
    check_count(384)
    page.locator('.railPoint').last.click()
    page.locator('#timeActions [data-action=fullView]').click()
    check_count(384)
    page.locator('.hits [data-value="2026-12-03"]').click()
    assert page.locator('.dateGroup .entry').count() == 114
    assert '持续讨论 102' in page.locator('#chronology').inner_text()
    row = page.locator('.entry').filter(has_text='参议院银行委员会听证及作伪证指控').first
    row.locator('[data-action=focusEvent]').click()
    assert page.evaluate("view.selected['2026-12-03']===1545")
    assert page.locator('.eventCurve').count() == 1
    row.locator('[data-action=sources]').click()
    assert '2026-12-03' in page.locator('dialog article').first.inner_text()
    page.locator('dialog .item').first.click()
    assert page.locator('dialog .body').first.is_visible()
    page.keyboard.press('Escape')
    back = page.locator('#timeActions [data-action=fullView]')
    back.click()
    check_count(384)
    november = page.locator('#months [data-value="2026-11"]')
    assert '300 个事件' in november.inner_text()
    november.click()
    assert page.locator('.dateGroup .entry').count() == 300
    assert page.evaluate("chartDays.length===101 && !view.range && !!$('.monthBand')")
    page.locator('.dateGroup .dateTitle').first.click()
    page.locator('#timeActions [data-action=showDate]').click()
    assert page.locator('.dateGroup .entry').count() == 300
    page.locator('#timeActions [data-action=expandMonth]').click()
    assert page.evaluate("chartDays.length===30 && chartDays.every(d=>d.startsWith('2026-11'))")
    check_rail()
    dot.click()
    assert page.evaluate('chartDays.length===30 && !!view.cluster')
    page.locator('#timeActions [data-action=showDate]').click()
    assert page.evaluate('chartDays.length===30 && !view.cluster')
    page.locator('#period [data-action=fullView]').click()
    check_count(384)
    page.locator('.hits').scroll_into_view_if_needed()
    a, b = [page.locator(f'.hits [data-value="2026-11-{d}"]').bounding_box() for d in (10, 15)]
    page.mouse.move(a['x']+a['width']/2, a['y']+50)
    page.mouse.down()
    page.mouse.move(b['x']+b['width']/2, b['y']+50, steps=8)
    page.mouse.up()
    assert page.evaluate('view.range') == ['2026-11-10', '2026-11-15']
    back.click()
    check_count(384)
    page.select_option('#scope', 'all')
    check_count(1232)
    november.click()
    back.click()
    check_count(1232)
    assert page.locator('#undated .entry').count() == 35
    page.select_option('#scope', 'other')
    check_count(848)
    page.select_option('#scope', 'linked')
    page.select_option('#issueFilter', 'T1')
    assert page.evaluate("view.events.length>0&&view.events.every(e=>e.topics.includes('T1'))")
    page.select_option('#issueFilter', '')
    page.fill('#eventSearch', '听证')
    check_rail()
    assert page.evaluate("view.events.length>0&&view.events.every(e=>e.label.includes('听证'))")
    page.fill('#eventSearch', '')
    check_count(384)


def verify_weibo(page):
    page.locator('[data-action=platform][data-value=weibo]').click()
    assert page.evaluate('''() => {
      const expected=records.filter(r=>docs[r].platform==='weibo'&&docs[r].tags.includes(sub||tid));
      if(expected.length!==lists[1].length || !lists[1].every((r,i)=>r===expected[i]))return false;
      if(![...main.querySelectorAll('details .plot polyline')].every(line=>line.points.length===chartDays.length))return false;
      const daily={};
      for(const r of expected)daily[docs[r].day]=(daily[docs[r].day]||0)+1;
      const hits=[...main.querySelectorAll('.hits button')];
      const curve=$('#heat .plot polyline[stroke="'+colors.weibo+'"]');
      const top=Number([...main.querySelectorAll('.tick span')].at(-1).textContent.replaceAll(',',''));
      return hits.length===chartDays.length && hits.every(({dataset:{value:d,tip}},i)=>{
        const n=daily[d]||0;
        return d===chartDays[i] && tip.split('　').includes(`微博 ${fmt(n)}`) &&
          (hits.length===1 || Math.round(top*(1-curve.points[i].y/100))===n);
      }) && Object.keys(daily).every(d=>hits.some(h=>h.dataset.value===d));
    }''')


def verify(page, width, file):
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(file.resolve().as_uri())
    verify_heat(page)
    if page.locator('#explorer').count():
        verify_timeline(page)
    assert page.evaluate("days.length===102 && days[0]==='2026-09-01' && days.at(-1)==='2026-12-11'")
    assert page.locator('.flow .node').count() == page.evaluate('D.path.length')
    page.locator('.hits button').first.click()
    assert page.locator('.hits .selected').get_attribute('data-value') == page.evaluate('chartDays[0]')
    assert page.evaluate('''() => {
      const steps=[...main.querySelectorAll('.flow .step')];
      const boxes=steps.map(el=>el.querySelector('.node').getBoundingClientRect());
      if(!steps.every((el,i)=>el.querySelector('.node').dataset.value===D.path[i]
        && Math.abs(boxes[i].top-boxes[0].top)<1 && (!i||boxes[i].left>boxes[i-1].right)
        && Math.abs(el.querySelectorAll('.up .twig').length-el.querySelectorAll('.down .twig').length)<=1))return false;
      const twigs=[...main.querySelectorAll('.flow .twig')];
      return twigs.length===Object.keys(D.branches).length && twigs.every(el=>{
        const card=el.querySelector('[data-action=topic]'),b=D.branches[card.dataset.value];
        const parent=el.closest('.step').querySelector('.node'),up=!!el.closest('.up');
        const node=parent.getBoundingClientRect(),leaf=card.getBoundingClientRect();
        const link=el.querySelector('path').getBoundingClientRect();
        const direction=b.count?(b.pair.startsWith(b.parent+':')?'out':'in'):'none';
        return leaf.width>0 && leaf.height>0 && parent.dataset.value===b.parent
          && el.dataset.dir===direction && (up?leaf.bottom<node.top:leaf.top>node.bottom)
          && Math.abs(link.top-(up?leaf.bottom:node.bottom))<1
          && Math.abs(link.bottom-(up?node.top:leaf.top))<1
          && el.querySelector('[data-action=edge]').dataset.value===b.pair;
      });
    }''')
    assert page.evaluate("ids.every(t=>main.querySelector(`[data-action=topic][data-value='${t}']`))")
    assert page.evaluate('document.body.scrollWidth<=innerWidth')
    assert page.evaluate('''() => {
      const flow=$('.flow'),bounds=flow.getBoundingClientRect();
      const boxes=[...flow.querySelectorAll('button')].map(el=>el.getBoundingClientRect());
      return (innerWidth<1000||flow.scrollWidth===flow.clientWidth) &&
        boxes.every((b,i)=>b.top>=bounds.top-1&&b.bottom<=bounds.bottom+1&&b.left>=bounds.left-1&&b.right<=bounds.left+flow.scrollWidth+1&&
        boxes.slice(i+1).every(a=>a.left>=b.right-1||a.right<=b.left+1||a.top>=b.bottom-1||a.bottom<=b.top+1));
    }''')
    for edge in page.locator('.flow [data-action=edge]').all():
        edge.click()
        page.locator('[data-action=pairLog]').click()
        page.keyboard.press('Escape')
    for entity in page.locator('.flow .entity').all():
        entity.click()
        assert page.locator('dialog h2').inner_text() == entity.inner_text()
        page.keyboard.press('Escape')
    total = 0
    for tid in page.evaluate('ids'):
        page.locator(f'main [data-action=topic][data-value={tid}]').first.click()
        page.wait_for_selector('.tabs')
        total += page.locator('.tabs button').count()-1
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        assert page.evaluate('''() => {
          const ps=[...$('#heat .plot polyline').points], brk=$('#heat .brk');
          return ps.every((p,i)=>!i||p.x>ps[i-1].x) && ps[0].x===0 && ps.at(-1).x===1000
            && (xbreak<0 || (brk && parseFloat(brk.style.left)===8 && Math.abs(ps[xbreak].x-80)<.6));
        }''')
        assert page.evaluate('''Object.values(D.bridges).flat().every(
            ([ref,quote])=>docs[ref].text.includes(quote))''')
        if page.evaluate('lists[1].some(r=>docs[r].labels[tid])'):
            selected = page.evaluate('lists[1].map(r=>docs[r].labels[tid]).find(Boolean)[0]')
            page.locator(f'[data-value="0{selected}"]').click()
            assert page.evaluate('l=>lists[1].length>0&&lists[1].every(r=>docs[r].labels[tid][0]===l)', selected)
        if page.locator('#posts .item').count():
            page.locator('#posts .item').first.click()
            page.keyboard.press('Escape')
        verify_weibo(page)
        if page.evaluate('lists[1].length'):
            day = page.evaluate('docs[lists[1][0]].day')
            page.locator(f'.hits [data-value="{day}"]').click()
            assert page.evaluate('''d=>lists[1].length===groups[tid].filter(r=>
                docs[r].platform==='weibo'&&docs[r].day===d).length''', day)
        for tab in page.locator('.tabs button').all()[1:]:
            tab.click()
            verify_weibo(page)
        page.locator('[data-action=home]').click()
        page.wait_for_selector('.flow')
    assert total == page.evaluate('Object.keys(T).length-ids.length')
    page.locator('[data-action=log]').first.click()
    assert page.locator('#content > details').count() == 5
    page.keyboard.press('Escape')
    print(width, page.evaluate("""()=>({
      path:D.path, branches:Object.keys(D.branches).length,
      topics:ids.length, subtopics:Object.keys(T).length-ids.length, linked:records.length,
      weibo:records.filter(r=>source(r)==='weibo').length,
      news:records.filter(news).length, bluesky:records.filter(r=>source(r)==='bluesky').length,
      direct:records.filter(r=>docs[r].direct).length,
      labels:ids.map(t=>groups[t].filter(r=>docs[r].labels[t]).length),
      bridges:Object.values(D.bridges).flat().length,
      traceable:D.queries.filter(x=>x.found).length
    })"""))


if __name__ == '__main__':
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome')
        errors = []
        for width in [1400, 1000, 390]:
            page = browser.new_page()
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.set_default_timeout(4000)
            verify(page, width, Path(sys.argv[1] if len(sys.argv)>1 else 'outputs/demo/jensen_rumor_geopolitics_issues.html'))
            page.close()
        browser.close()
        assert not errors, errors
