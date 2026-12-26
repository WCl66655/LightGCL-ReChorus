"""Generate the editable report and typeset PDF from completed experiment records."""
from pathlib import Path
import json
import re
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report'
datasets = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']
labels = {'Grocery_and_Gourmet_Food': 'Grocery', 'MovieLens_1M': 'MovieLens-1M'}
models = ['BPRMF', 'LightGCN', 'LightGCL']
records = {}
for p in (ROOT / 'results').glob('*/metrics.json'):
    r = json.loads(p.read_text())
    if r['tag'] != 'pilot':
        records[(r['dataset'], r['model'], r['tag'])] = r
def get(ds, model, tag='main'):
    return records[(ds, model, tag)]
def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])
stats = json.loads((ROOT / 'results/data_manifest.json').read_text())
data_table = table(['数据集', '用户', '物品', '训练', '验证/测试', '密度'],
    [[labels[ds], s['users'], s['items'], s['split_sizes']['train'], s['split_sizes']['test'], f"{s['density']:.5f}"] for ds, s in stats.items()])
main_table = table(['数据集/模型', 'HR@5', 'NDCG@5', 'HR@20', 'NDCG@20'],
    [[labels[ds] + '/' + m] + [f"{get(ds,m)['test'][key]:.4f}" for key in ['HR@5','NDCG@5','HR@20','NDCG@20']] for ds in datasets for m in models])
analyses = []
for ds in datasets:
    ours = get(ds, 'LightGCL')['test']['NDCG@20']
    vals = {m: get(ds, m)['test']['NDCG@20'] for m in models}
    winner = max(vals, key=vals.get)
    deltas = '、'.join(f"相对 {m} {'提高' if ours>=vals[m] else '降低'} {abs(ours/vals[m]-1)*100:.2f}%" for m in models[:2])
    analyses.append(f"{labels[ds]} 上，LightGCL 的测试 NDCG@20 为 {ours:.4f}，{deltas}；本设置下该指标最高的是 {winner}。")
analyses.append('两数据集结果反映的是本次固定预算下的算法表现。图结构、层聚合尺度和正则化均会影响优化轨迹，不能把与 LightGCN 的全部差异直接解释为对比学习的独立贡献。消融实验提供了更接近单变量控制的证据。')
analyses.append('一种可能解释是，直接迁移的对比权重与新数据上的排序目标强度不匹配；全节点分母和正对得分截断可能改变表示与分数尺度。这是待检验的机制假设，不能仅凭性能下降断定 SVD 无效，也不能据此否定原论文在不同数据和协议下的结论。')
curves = []
for ds in datasets:
    pieces = [f"{m} 为第 {get(ds,m)['best_epoch']}/{get(ds,m)['epochs_run']} 轮" for m in models]
    curves.append(f"{labels[ds]} 的最优轮次/实际轮数：" + '，'.join(pieces) + '。')
curves.append('若最佳轮次位于训练上限，说明本次预算尚不足以确认收敛；不应将该结果解释为充分调优后的最终排名。')
tags = [('no_cl', '无对比'), ('cl005', '权重0.05/q5'), ('main', '权重0.2/q5'), ('rank1', '权重0.2/q1'), ('rank10', '权重0.2/q10')]
ab_table = table(['Grocery 配置', '验证NDCG@20', '测试HR@20', '测试NDCG@20', '最优轮'],
    [[label, f"{get(datasets[0],'LightGCL',tag)['dev']['NDCG@20']:.4f}", f"{get(datasets[0],'LightGCL',tag)['test']['HR@20']:.4f}",
      f"{get(datasets[0],'LightGCL',tag)['test']['NDCG@20']:.4f}", get(datasets[0],'LightGCL',tag)['best_epoch']] for tag,label in tags])
ab_main, ab_no = get(datasets[0], 'LightGCL'), get(datasets[0], 'LightGCL', 'no_cl')
delta = ab_main['test']['NDCG@20'] - ab_no['test']['NDCG@20']
best_tag, best_label = max(tags, key=lambda x: get(datasets[0], 'LightGCL', x[0])['dev']['NDCG@20'])
ab_analysis = f"加入默认对比项后，测试 NDCG@20 相对无对比变体变化 {delta:+.4f}。在这些有限配置中，验证指标最高的是“{best_label}”，其对应测试 NDCG@20 为 {get(datasets[0],'LightGCL',best_tag)['test']['NDCG@20']:.4f}。此比较展示了超参数敏感性；主表仍保留事先确定的默认配置，没有按测试表现替换结果。"
full = json.loads((ROOT / 'results/full_ranking.json').read_text())
full_table = table(['全量排序/模型', 'HR@20', 'NDCG@20'], [[labels[r['dataset']] + '/' + r['model'], f"{r['HR@20']:.4f}", f"{r['NDCG@20']:.4f}"] for r in full])
full_analysis = []
for ds in datasets:
    ordering = sorted([r for r in full if r['dataset'] == ds], key=lambda r: r['NDCG@20'], reverse=True)
    sampled_order = sorted(models, key=lambda m: get(ds,m)['test']['NDCG@20'], reverse=True)
    is_same = [r['model'] for r in ordering] == sampled_order
    full_analysis.append(f"{labels[ds]} 全量 NDCG@20 排序为 " + ' > '.join(r['model'] for r in ordering) + f"，与采样协议的模型排序{'一致' if is_same else '不完全一致'}。")
replacements = {'DATA_TABLE': data_table, 'MAIN_TABLE': main_table, 'MAIN_ANALYSIS': ''.join(analyses),
                'CURVE_ANALYSIS': ''.join(curves), 'ABLATION_TABLE': ab_table, 'ABLATION_ANALYSIS': ab_analysis,
                'FULL_TABLE': full_table, 'FULL_ANALYSIS': ''.join(full_analysis)}
text = (REPORT / 'report_template.md').read_text(encoding='utf-8')
for key, value in replacements.items():
    text = text.replace('{{' + key + '}}', value)
assert '{{' not in text
(REPORT / '第7组-LightGCL复现报告.md').write_text(text, encoding='utf-8')
count = len(re.findall(r'[\u4e00-\u9fff]', text))
(REPORT / 'report_check.json').write_text(json.dumps({'chinese_characters': count, 'figures': text.count('!['), 'identity_and_repository_pending': '待填写' in text}, indent=2), encoding='utf-8')
assert 3000 <= count <= 5000, count

font_path = Path('C:/Windows/Fonts/msyh.ttc')
bold_path = Path('C:/Windows/Fonts/msyhbd.ttc')
if font_path.exists():
    pdfmetrics.registerFont(TTFont('CN', str(font_path)))
    pdfmetrics.registerFont(TTFont('CN-Bold', str(bold_path)))
else:
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    # Cross-platform fallback; use the registered CJK font in both styles.
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    font_path = None
normal_font = 'CN' if font_path else 'STSong-Light'
bold_font = 'CN-Bold' if font_path else 'STSong-Light'
styles = {
 'body': ParagraphStyle('body', fontName=normal_font, fontSize=10, leading=17, spaceAfter=7, wordWrap='CJK', alignment=TA_JUSTIFY),
 'h1': ParagraphStyle('h1', fontName=bold_font, fontSize=20, leading=30, spaceAfter=18, textColor=colors.HexColor('#163B55')),
 'h2': ParagraphStyle('h2', fontName=bold_font, fontSize=13, leading=22, spaceBefore=14, spaceAfter=7, keepWithNext=True, textColor=colors.HexColor('#163B55')),
 'h3': ParagraphStyle('h3', fontName=bold_font, fontSize=10.5, leading=19, spaceBefore=9, spaceAfter=5, keepWithNext=True),
 'caption': ParagraphStyle('caption', fontName=normal_font, fontSize=8.2, leading=13, alignment=TA_CENTER, spaceAfter=9),
 'cell': ParagraphStyle('cell', fontName=normal_font, fontSize=7.6, leading=11, wordWrap='CJK'),
 'math': ParagraphStyle('math', fontName='Courier', fontSize=8, leading=12, leftIndent=10, spaceAfter=3),
}
story = []
lines = text.splitlines()
i = 0
equation_number = 0
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1
        continue
    if line.startswith('```'):
        equation_number += 1
        formulas = []
        i += 1
        while i < len(lines) and not lines[i].startswith('```'):
            formulas.append(Paragraph(escape(lines[i]), styles['math']))
            i += 1
        equation_path = REPORT / 'equations' / f'equation_{equation_number}.png'
        if equation_path.exists():
            img = Image(str(equation_path))
            img.drawHeight *= 465 / img.drawWidth
            img.drawWidth = 465
            story.append(KeepTogether([img, Spacer(1, 6)]))
        else:
            story.append(KeepTogether(formulas + [Spacer(1, 5)]))
    elif line.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            cells = [x.strip() for x in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r'[-: ]+', c) for c in cells):
                rows.append([Paragraph(escape(c), styles['cell']) for c in cells])
            i += 1
        columns = len(rows[0])
        widths = {3: [281, 100, 100], 5: [157, 81, 81, 81, 81], 6: [109, 60, 60, 85, 92, 75]}[columns]
        t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EFF4')),
                              ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6F8FA')]),
                              ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#7192A8')),
                              ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t, Spacer(1, 10)])
        continue
    elif line.startswith('!['):
        match = re.match(r'!\[(.*?)\]\((.*?)\)', line)
        caption, path = match.groups()
        img = Image(str(REPORT / path))
        img.drawHeight *= 481 / img.drawWidth
        img.drawWidth = 481
        story.append(KeepTogether([img, Paragraph(escape(caption), styles['caption'])]))
    else:
        level = 3 if line.startswith('### ') else 2 if line.startswith('## ') else 1 if line.startswith('# ') else 0
        s = styles['h' + str(level)] if level else styles['body']
        if line.startswith('本组代码仓库：https://'):
            url = escape(line.split('：',1)[1])
            story.append(Paragraph(f'本组代码仓库：<a href="{url}" color="#126781">{url}</a>', s))
        else:
            story.append(Paragraph(escape(re.sub(r'^#+ ', '', line)), s))
    i += 1

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#C4D2DC'))
    canvas.line(57, 41, 538, 41)
    canvas.setFont(normal_font, 8)
    canvas.setFillColor(colors.HexColor('#587083'))
    canvas.drawString(57, 28, '第 7 组  |  LightGCL / ReChorus')
    canvas.drawRightString(538, 28, str(doc.page))
    canvas.restoreState()

pdf = REPORT / '第7组-LightGCL复现报告.pdf'
doc = SimpleDocTemplate(str(pdf), pagesize=(595.28, 841.89), leftMargin=57, rightMargin=57,
                        topMargin=47, bottomMargin=55, title='第7组 LightGCL 在 ReChorus 框架上的复现与分析', author='第7组')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print('Created', pdf, 'Chinese chars:', count)
