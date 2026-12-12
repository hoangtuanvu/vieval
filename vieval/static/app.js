/* vieval web: one page in plain JavaScript, served by `python -m vieval serve`.
   No framework and nothing loaded from elsewhere, so it works on an air-gapped cluster.
   Every piece of data reaches the page as text nodes, never parsed as HTML: answers are model output. */
(function () {
  'use strict';

  const $top = document.getElementById('top');
  const $main = document.getElementById('main');
  const $foot = document.getElementById('foot');
  const $modal = document.getElementById('modal');
  const STATUSES = ['all', 'wrong', 'right', 'differ', 'diacritics', 'language', 'unparsed', 'invalid', 'unscored', 'noanswer'];
  const RUNGS = ['raw', 'nfc', 'basic', 'tone', 'iy', 'number'];
  const ACTIVE = ['queued', 'running', 'scoring'];

  const store = {
    get(k, d) { try { const v = localStorage.getItem('vieval.' + k); return v === null ? d : v; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('vieval.' + k, String(v)); } catch (e) { /* storage off: keep going */ } },
  };

  // --- words ------------------------------------------------------------------------------------
  const I18N = {
    en: {
      'nav.leaderboard': 'Leaderboard', 'nav.benchmarks': 'Benchmarks', 'nav.new': 'New run', 'nav.card': 'Progress card',
      'loading': 'Loading…', 'error': 'Error:', 'notfound': 'There is no page here.',
      'err.network': 'The server did not answer: is `python -m vieval serve` still running?',
      'err.token': 'This server needs its token: open this page once as /?token=<your token>; the browser then keeps a cookie.',
      'fair': 'Fair', 'official': 'Official', 'off': 'off.', 'items': 'items', 'run': 'Run', 'model': 'Model',
      'lang': 'Lang', 'finished': 'Finished', 'benchmark': 'Benchmark', 'allBenchmarks': 'All benchmarks',
      'status': 'Status', 'question': 'Question', 'reference': 'Reference', 'answer': 'Answer', 'choices': 'Choices',
      'answered': 'answered', 'errors': 'errors', 'close': 'Close', 'prev': 'Previous', 'next': 'Next',
      'page': 'Page {page} of {pages}', 'copy': 'Copy', 'copied': 'Copied', 'copyFailed': 'Copy failed: select the text and copy it',
      'noAnswer': 'no answer', 'all': 'all', 'task': 'Task', 'yes': 'yes', 'no': 'no',
      'st.done': 'done', 'st.running': 'running', 'st.scoring': 'scoring', 'st.queued': 'queued', 'st.unscored': 'not scored',
      'st.unfinished': 'unfinished', 'st.stale': 'scores out of date', 'st.failed': 'failed', 'st.stopped': 'stopped',
      'st.incomplete': 'incomplete', 'st.interrupted': 'interrupted', 'st.newer': 'from a newer vieval: upgrade',
      'run.leftOut': '{n} without an answer, left out of the score', 'lb.incomplete': 'incomplete: {answered}/{items} answered',
      'run.incompleteHead': 'Incomplete: {failed} of {items} items have no answer, left out of the scores.',
      'gap.media': '{n} with no clip or image on this machine', 'gap.request': '{n} refused by the server',
      'gap.transport': '{n} with no reply from the server', 'gap.response': '{n} with an unusable reply',
      'gap.refused': '{n} to an address the page may not call', 'gap.other': '{n} failed calls',
      'gap.local': '{n} this machine could not send',
      'gap.notAsked': '{n} not asked', 'gap.noRollout': '{n} with no Gym rollout',
      'fix.media': 'Put the file where the benchmark expects it, then run the same command again: only the items without an answer are asked.',
      'fix.request': 'Each item shows what the server said: often a clip or prompt too large for the server\'s flags.',
      'fix.transport': 'The server was unreachable, busy or too slow: run the same command again.',
      'fix.response': 'The server answered something that is not the API\'s: check the server, then run again.',
      'fix.refused': 'The page may not call this address: start the run from the command line.',
      'fix.local': 'Nothing was sent: each item says why (a media path outside its folder, a task this vieval does not know, text UTF-8 cannot carry). Fix the benchmark, check it with vieval check, then run the same command again.',
      'fix.other': 'Each item shows its error: run the same command again.',
      'fix.notAsked': 'The run stopped before asking them: run the same command again.',
      'fix.noRollout': 'The Gym export leaves out items whose clip or image is missing, and keeps failed rollouts apart.',
      'cmp.dropped': '{n} without an answer left out', 'why.7': 'no answer',
      'verdict.better': 'better', 'verdict.worse': 'worse', 'verdict.same': 'no evidence of a change',
      'lb.title': 'Leaderboard',
      'lb.sub': '{runs} runs on {benches} benchmarks. Each cell: the fair score, the official one in grey, then the 95% interval and the number of items. The shade compares the runs within a column.',
      'lb.empty': 'No runs in {dir} yet. Start one on the New run page, or point --runs at a folder of run folders.',
      'lb.pick': 'Tick two runs to compare them.', 'lb.picked': 'A = {a}, B = {b}', 'lb.compare': 'Compare', 'lb.tick': 'Select {run}',
      'run.review': 'Review answers', 'run.compareWith': 'Compare with…', 'run.score': 'Score it now',
      'run.notScored': 'This run has no scores yet.', 'run.stale': 'Answers came in after the last scoring: the scores below are out of date.',
      'run.benchMissing': 'benchmark folder not found: no questions or images',
      'run.ladder': 'Where the points go',
      'run.ladderNote': 'The text items’ {metric} at each rung of Vietnamese normalisation. The last bar adds answers right except for their diacritics: a fluency problem, not scored.',
      'run.noLadder': 'No text answers here: the ladder applies to short and open answers.',
      'run.language': 'Language fidelity', 'run.noLanguage': 'No Vietnamese text reference to check here (choice and yes/no items).',
      'run.checked': '{n} answers expected in Vietnamese (a Vietnamese reference, or a Vietnamese question without one)', 'run.untranslated': 'Untranslated words', 'run.anyLeak': 'Answers with another script',
      'run.health': 'Run health', 'run.byTask': 'By task', 'run.byMeta': 'By meta field',
      'run.noMeta': 'The items carry no meta field to break the scores down by.', 'run.field': 'Field',
      'run.sliceNote': 'Small slices have wide intervals: read them as pointers, not verdicts.',
      'run.diacriticsOnly': 'Right except diacritics', 'run.ofWrong': 'of {n} wrong text answers', 'run.parsed': 'Parsed',
      'run.reviewTally': 'Native review: {reviewed} answers; the reader agrees with the fair score on {agree} of {judged} ({rate}).',
      'run.planned': 'Planned', 'run.answered': 'Answered',
      'h.errors': 'Failed calls', 'h.missing': 'Missing answers', 'h.unparsed': 'Unparsed answers', 'h.notCompliant': 'Ignored constraint',
      'h.cut': 'Cut at max_tokens', 'h.p50': 'Latency p50', 'h.p95': 'Latency p95', 'h.tokens': 'Output tokens, median',
      'rung.raw': 'raw', 'rung.nfc': '+NFC', 'rung.basic': '+basic', 'rung.tone': '+tone', 'rung.iy': '+i/y', 'rung.number': '+number', 'rung.fold': '+diacritics only',
      'langname.vi': 'Vietnamese', 'langname.mixed': 'mixed', 'langname.en': 'English', 'langname.other': 'other script', 'langname.short': 'too short to tell',
      'items.title': 'Answers', 'items.search': 'Search question, reference or answer', 'items.total': '{n} answers',
      'items.none': 'No answer matches.', 'items.nPerPage': '{n} per page', 'items.perPage': 'Answers per page',
      'status.all': 'All', 'status.wrong': 'Wrong', 'status.right': 'Right', 'status.differ': 'Official ≠ fair',
      'status.diacritics': 'Right except diacritics', 'status.language': 'Language issue', 'status.unparsed': 'Unparsed', 'status.noanswer': 'No answer',
      'status.invalid': 'Not in the requested form', 'status.unscored': 'No reference',
      'flag.differ': 'official ≠ fair', 'flag.diacritics': 'diacritics only', 'flag.lang': 'answer in {lang}', 'flag.leak': 'script: {script}',
      'flag.unparsed': 'unparsed', 'flag.cut': 'cut at max_tokens', 'flag.notCompliant': 'ignored constraint', 'flag.error': 'call failed', 'flag.missing': 'not answered',
      'flag.invalid': 'not in the requested form', 'flag.unscored': 'no reference',
      'why.0': 'official and fair disagree', 'why.1': 'right except for diacritics', 'why.2': 'answer language: {lang}',
      'why.3': 'no reference; not in the requested form', 'why.4': 'no reference: a reader judges it', 'why.5': 'scored wrong', 'why.6': 'scored right',
      'unscored': 'unscored', 'unscored.long': 'unscored (references withheld)',
      'unscored.note': 'The references are withheld, so nothing here is scored. What needs no reference is measured: answers, whether closed answers can be read and have the requested form (Có/Không, a letter, a {"start", "end"} span), the language of text answers, cut answers and speed. A native reader judges the answers on the Review page.',
      'unscored.partial': '{scored} of {items} items scored; {unscored} have no reference and are measured only',
      'unscored.items': 'Without reference', 'unscored.sub': 'measured, not scored', 'lb.read': '{pct}% read',
      'run.closedParsed': 'Closed answers read', 'run.closedValid': 'Closed answers in form', 'run.asAsked': 'In the asked language',
      'run.valid': 'Valid', 'run.scored': 'Scored', 'h.invalid': 'Not in the requested form',
      'run.readerRight': 'Native review: {reviewed} answers; the reader judged {right} of {judged} answers without a reference right ({rate}).',
      'rv.readerRight': 'without a reference, judged right: {right} of {judged} ({rate})',
      'item.noRef': 'No reference: a native reader judges this answer on the Review page.',
      'item.clip': 'clip', 'item.noClip': 'no clip', 'item.video': 'The item’s clip',
      'item.clipMissing': 'The clip is not in the benchmark’s media folder: {path}',
      'item.clipUnplayable': 'This browser cannot play this clip (its video codec, often MPEG-4 Part 2); a model server still reads it.', 'item.download': 'Download the clip',
      'cmp.unscored': 'Benchmarks without references', 'cmp.unscoredNote': 'No paired score: what needs no reference, A → B.',
      'item.noMedia': 'No image or clip for this item.', 'item.prompt': 'The prompt sent', 'item.review': 'Native review',
      'item.ladder': 'This answer at each rung', 'item.details': 'Details', 'item.image': 'The item’s image',
      'd.task': 'task', 'd.latency': 'latency', 'd.tokens': 'tokens in / out', 'd.finish': 'finish reason', 'd.compliant': 'constraint applied',
      'd.reasoning': 'reasoning characters', 'd.langs': 'language (reference / answer)', 'd.untranslated': 'untranslated words', 'd.model': 'model', 'd.error': 'error',
      'cmp.title': 'Compare two runs',
      'cmp.sub': 'B against A on the items both answered, benchmark by benchmark: the paired change in fair score, its 95% interval, p and the verdict. “No evidence of a change” means noise, however large the points look.',
      'cmp.needTwo': 'Comparing needs two scored runs.', 'cmp.noCommon': 'These two runs share no scored item.', 'cmp.swap': 'Swap A and B',
      'cmp.items': 'Paired items', 'cmp.change': 'Change, B − A', 'cmp.interval': '95% interval', 'cmp.verdict': 'Verdict',
      'cmp.detectable': 'Detectable', 'cmp.flips': 'Items that flipped', 'cmp.flipsNote': 'An item counts as right at a fair score of {right} or more. Click one to open the run that got it wrong.',
      'cmp.a2b': 'A right → B wrong', 'cmp.b2a': 'B right → A wrong', 'cmp.shown': 'showing {shown} of {total}', 'cmp.noFlips': 'none',
      'cmp.subset': 'A has {a}, B has {b}', 'cmp.plot': 'change and interval',
      'cmp.settings': 'These two runs were not generated alike, so a change may come from the settings, not the model:',
      'bm.title': 'Benchmarks', 'bm.sub': 'Every benchmark folder under --bench or used by a run.',
      'bm.empty': 'No benchmark folder found. Start the server with --bench <folder>.',
      'bm.source': 'Source', 'bm.licence': 'Licence', 'bm.metrics': 'Metrics', 'bm.official': 'Official scoring', 'bm.splits': 'Splits',
      'bm.usedBy': 'Used by', 'bm.path': 'Folder', 'bm.textOnly': 'text only: census and power, no run', 'bm.notes': 'Notes', 'bm.notListed': 'not under --bench',
      'bm.censusRun': 'Census', 'bm.censusNote': 'How the references are spelled, and what that costs under exact match before any model answers.',
      'bm.power': 'How big a change each set can detect',
      'bm.powerNote': 'One run’s 95% interval at 50% accuracy, and the smallest change a paired comparison detects 80% of the time when 10% or 25% of the items disagree between the two runs.',
      'bm.powerN': 'Your own set sizes', 'bm.powerApply': 'Update', 'bm.oneRun': '±95%, one run', 'bm.det10': 'detectable, 10% disagree',
      'bm.det25': 'detectable, 25% disagree', 'bm.set': 'Set', 'bm.split': 'Split', 'bm.power1': 'Power',
      'cen.textItems': 'Text items', 'cen.answers': 'References', 'cen.nonNfc': 'Items with decomposed Unicode', 'cen.clash': 'A question and its answer spell a word differently',
      'cen.invalid': 'Tokens that are not Vietnamese syllables', 'cen.kind': 'Variation', 'cen.words': 'Words both ways',
      'cen.using': 'Items using them', 'cen.lost': 'Items lost, at least', 'cen.share': 'Share', 'col.items': 'Items', 'run.thinkingDefault': 'default',
      'cen.tone': 'tone placement (hòa / hoà)', 'cen.iy': 'i / y (kỹ / kĩ)', 'cen.nfc': 'decomposed Unicode', 'cen.any': 'any spelling',
      'cen.top': 'Words spelled both ways', 'cen.clashes': 'Question and answer disagree', 'cen.none': 'none',
      'new.title': 'New run',
      'new.sub': 'Answer benchmarks with a model behind an OpenAI-compatible endpoint, then score. The page calls vieval’s own Python functions and never runs a shell command. It reaches the endpoints the server registered, whose keys stay on the server, or an address on this machine, which gets no key.',
      'new.server': 'Server URL', 'new.endpoint': 'Endpoint', 'new.local': 'A server on this machine (type its address)',
      'new.localHint': 'Only an address on this machine (localhost, 127.0.0.1): the server’s operator registers others with --endpoint NAME=URL.',
      'new.keyed': 'key on the server', 'new.loadModels': 'Load models', 'new.model': 'Model', 'new.firstModel': 'the server’s first model',
      'new.modelsLoaded': '{n} models served', 'new.modelLoaded1': '1 model served', 'new.so': 'Structured outputs', 'new.thinking': 'Thinking', 'new.default': 'default (send nothing)',
      'new.on': 'on', 'new.off': 'off', 'new.lang': 'Prompt language', 'new.limit': 'Items per benchmark',
      'new.limitHint': 'Empty: all. The same seeded subset every time, so runs compare item by item.', 'new.benchmarks': 'Benchmarks',
      'new.name': 'Run name', 'new.nameHint': 'Letters, digits, . _ -. The name of an earlier run of the same model resumes it.',
      'new.advanced': 'Advanced', 'new.workers': 'Parallel requests', 'new.timeout': 'Timeout, seconds', 'new.seed': 'Seed',
      'new.start': 'Start run', 'new.doctor': 'Doctor', 'new.doctorNote': 'Quick requests that show what the endpoint supports, before a long run.',
      'new.doctorRunning': 'Checking the endpoint…', 'new.jobs': 'Runs started from this page', 'new.noJobs': 'None yet.',
      'new.pickBench': 'Pick at least one benchmark.', 'new.noBench': 'No benchmark folder to run: start the server with --bench <folder>.',
      'job.progress': '{answered} / {total} answered, {errors} errors', 'job.scoring': 'scoring', 'job.stop': 'Stop', 'job.open': 'Open the run',
      'rv.title': 'Review: {run}',
      'rv.sub': 'A native reader checks the automatic score, or judges an answer that has no reference, the most informative answers first (the order of `vieval review`). Keys: 1 Đúng, 2 Sai, 3 Khó hiểu, ← → to move, k to play or pause the clip.',
      'rv.unreviewed': 'Unreviewed first', 'rv.progress': '{done} of {total} reviewed',
      'rv.agreement': 'the reader agrees with the fair score on {agree} of {judged} ({rate})', 'rv.hraw': 'reader right, score wrong: {n}',
      'rv.hwar': 'reader wrong, score right: {n}', 'rv.unclear': 'unclear: {n}', 'rv.note': 'Note (optional)', 'rv.clear': 'Clear',
      'rv.done': 'Every answer here is reviewed.', 'rv.empty': 'No answered item to review.', 'rv.auto': 'Automatic score', 'rv.why': 'Why it is here',
      'rv.position': '{i} of {n}', 'rv.right': 'right', 'rv.wrong': 'wrong', 'rv.unclearHint': 'unclear', 'rv.back': 'Back to the run',
      'rv.unreadable': 'review.json is not readable: fix or move it before reviewing more.',
      'card.title': 'Progress card', 'card.sub': 'Markdown for the team’s tracking doc: the latest run against the one before it.',
      'card.baseline': 'Baseline', 'card.latest': 'Latest', 'card.preview': 'Preview', 'card.none': 'No scored run yet.', 'card.alone': 'none (first run)',
      'foot': 'vieval {version} · runs in {dir}',
    },
    vi: {
      'nav.leaderboard': 'Bảng xếp hạng', 'nav.benchmarks': 'Bộ đánh giá', 'nav.new': 'Chạy mới', 'nav.card': 'Thẻ tiến độ',
      'loading': 'Đang tải…', 'error': 'Lỗi:', 'notfound': 'Không có trang này.',
      'err.network': 'Máy chủ không phản hồi: `python -m vieval serve` còn chạy không?',
      'err.token': 'Máy chủ này cần token: hãy mở trang này một lần với /?token=<token của bạn>; sau đó trình duyệt giữ một cookie.',
      'fair': 'Fair', 'official': 'Official', 'off': 'off.', 'items': 'câu', 'run': 'Lần chạy', 'model': 'Mô hình',
      'lang': 'Ngôn ngữ', 'finished': 'Hoàn thành', 'benchmark': 'Bộ đánh giá', 'allBenchmarks': 'Mọi bộ đánh giá',
      'status': 'Trạng thái', 'question': 'Câu hỏi', 'reference': 'Đáp án', 'answer': 'Câu trả lời', 'choices': 'Các phương án',
      'answered': 'đã trả lời', 'errors': 'lỗi', 'close': 'Đóng', 'prev': 'Trước', 'next': 'Sau',
      'page': 'Trang {page}/{pages}', 'copy': 'Sao chép', 'copied': 'Đã sao chép', 'copyFailed': 'Không sao chép được: hãy chọn văn bản rồi sao chép',
      'noAnswer': 'không có câu trả lời', 'all': 'tất cả', 'task': 'Loại câu hỏi', 'yes': 'có', 'no': 'không',
      'st.done': 'xong', 'st.running': 'đang chạy', 'st.scoring': 'đang chấm', 'st.queued': 'đang chờ', 'st.unscored': 'chưa chấm',
      'st.unfinished': 'chưa chạy xong', 'st.stale': 'điểm đã cũ', 'st.failed': 'lỗi', 'st.stopped': 'đã dừng',
      'st.incomplete': 'chưa đủ câu trả lời', 'st.interrupted': 'bị ngắt', 'st.newer': 'do vieval mới hơn ghi: hãy nâng cấp',
      'run.leftOut': '{n} câu không có câu trả lời, không tính vào điểm', 'lb.incomplete': 'chưa đủ: {answered}/{items} câu đã trả lời',
      'run.incompleteHead': 'Chưa đủ: {failed}/{items} câu không có câu trả lời, không tính vào điểm.',
      'gap.media': '{n} câu thiếu clip/ảnh trên máy', 'gap.request': '{n} câu bị server từ chối',
      'gap.transport': '{n} câu server không trả lời', 'gap.response': '{n} câu server trả về không dùng được',
      'gap.refused': '{n} câu gửi tới địa chỉ trang không được gọi', 'gap.other': '{n} lệnh gọi lỗi',
      'gap.local': '{n} câu máy này không gửi được',
      'gap.notAsked': '{n} câu chưa hỏi', 'gap.noRollout': '{n} câu không có rollout Gym',
      'fix.media': 'Đặt file vào đúng chỗ bộ đánh giá cần rồi chạy lại đúng lệnh cũ: chỉ các câu chưa có câu trả lời được hỏi.',
      'fix.request': 'Mỗi câu ghi lại lời server: thường là clip hoặc câu hỏi quá lớn so với cờ của server.',
      'fix.transport': 'Server không tới được, đang bận hoặc quá chậm: hãy chạy lại đúng lệnh cũ.',
      'fix.response': 'Server trả về thứ không đúng API: hãy kiểm tra server rồi chạy lại.',
      'fix.refused': 'Trang không được gọi tới địa chỉ này: hãy chạy từ dòng lệnh.',
      'fix.local': 'Chưa có gì được gửi đi: mỗi câu ghi lại lý do (đường dẫn ảnh/clip nằm ngoài thư mục, loại câu hỏi bản vieval này không biết, ký tự UTF-8 không mang được). Hãy sửa bộ đánh giá, kiểm tra bằng vieval check rồi chạy lại đúng lệnh cũ.',
      'fix.other': 'Mỗi câu ghi lại lỗi của nó: hãy chạy lại đúng lệnh cũ.',
      'fix.notAsked': 'Lần chạy dừng trước khi hỏi các câu này: hãy chạy lại đúng lệnh cũ.',
      'fix.noRollout': 'Bản export cho Gym bỏ qua các câu thiếu clip/ảnh, và để riêng các rollout lỗi.',
      'cmp.dropped': 'bỏ {n} câu không có câu trả lời', 'why.7': 'không có câu trả lời',
      'verdict.better': 'tốt hơn', 'verdict.worse': 'kém hơn', 'verdict.same': 'chưa có bằng chứng thay đổi',
      'lb.title': 'Bảng xếp hạng',
      'lb.sub': '{runs} lần chạy trên {benches} bộ đánh giá. Mỗi ô: điểm fair, điểm official màu xám, rồi khoảng tin cậy 95% và số câu. Độ đậm của màu so sánh các lần chạy trong cùng một cột.',
      'lb.empty': 'Chưa có lần chạy nào trong {dir}. Hãy bắt đầu ở trang Chạy mới, hoặc trỏ --runs vào thư mục chứa các lần chạy.',
      'lb.pick': 'Chọn hai lần chạy để so sánh.', 'lb.picked': 'A = {a}, B = {b}', 'lb.compare': 'So sánh', 'lb.tick': 'Chọn {run}',
      'run.review': 'Duyệt câu trả lời', 'run.compareWith': 'So sánh với…', 'run.score': 'Chấm điểm ngay',
      'run.notScored': 'Lần chạy này chưa được chấm điểm.', 'run.stale': 'Có câu trả lời mới sau lần chấm gần nhất: điểm dưới đây đã cũ.',
      'run.benchMissing': 'không tìm thấy thư mục bộ đánh giá: không có câu hỏi và ảnh',
      'run.ladder': 'Điểm mất ở đâu',
      'run.ladderNote': '{metric} của các câu trả lời dạng văn bản sau từng bước chuẩn hoá tiếng Việt. Thanh cuối cộng thêm các câu đúng nội dung nhưng sai dấu: lỗi viết tiếng Việt, không được tính điểm.',
      'run.noLadder': 'Không có câu trả lời dạng văn bản: thang này chỉ áp dụng cho câu trả lời ngắn và câu trả lời mở.',
      'run.language': 'Độ trung thành ngôn ngữ', 'run.noLanguage': 'Không có đáp án văn bản tiếng Việt để kiểm tra (câu trắc nghiệm và câu có/không).',
      'run.checked': '{n} câu trả lời cần bằng tiếng Việt (đáp án tiếng Việt, hoặc câu hỏi tiếng Việt không có đáp án)', 'run.untranslated': 'Từ chưa dịch', 'run.anyLeak': 'Câu trả lời lẫn chữ viết khác',
      'run.health': 'Tình trạng lần chạy', 'run.byTask': 'Theo loại câu hỏi', 'run.byMeta': 'Theo trường meta',
      'run.noMeta': 'Các câu không có trường meta nào để chia điểm.', 'run.field': 'Trường',
      'run.sliceNote': 'Nhóm nhỏ có khoảng tin cậy rộng: chỉ nên xem như gợi ý, không phải kết luận.',
      'run.diacriticsOnly': 'Đúng trừ dấu', 'run.ofWrong': 'trên {n} câu văn bản bị chấm sai', 'run.parsed': 'Đọc được',
      'run.reviewTally': 'Người bản ngữ đã duyệt {reviewed} câu; người duyệt đồng ý với điểm fair ở {agree}/{judged} câu ({rate}).',
      'run.planned': 'Dự kiến', 'run.answered': 'Đã trả lời',
      'h.errors': 'Lệnh gọi lỗi', 'h.missing': 'Thiếu câu trả lời', 'h.unparsed': 'Không đọc được', 'h.notCompliant': 'Bỏ qua ràng buộc',
      'h.cut': 'Bị cắt ở max_tokens', 'h.p50': 'Độ trễ p50', 'h.p95': 'Độ trễ p95', 'h.tokens': 'Token đầu ra, trung vị',
      'rung.raw': 'nguyên bản', 'rung.nfc': '+NFC', 'rung.basic': '+cơ bản', 'rung.tone': '+dấu thanh', 'rung.iy': '+i/y', 'rung.number': '+số', 'rung.fold': '+chỉ sai dấu',
      'langname.vi': 'tiếng Việt', 'langname.mixed': 'lẫn ngôn ngữ', 'langname.en': 'tiếng Anh', 'langname.other': 'chữ viết khác', 'langname.short': 'quá ngắn để xác định',
      'items.title': 'Câu trả lời', 'items.search': 'Tìm trong câu hỏi, đáp án hoặc câu trả lời', 'items.total': '{n} câu trả lời',
      'items.none': 'Không có câu nào khớp.', 'items.nPerPage': '{n} câu mỗi trang', 'items.perPage': 'Số câu mỗi trang',
      'status.all': 'Tất cả', 'status.wrong': 'Sai', 'status.right': 'Đúng', 'status.differ': 'Official ≠ fair',
      'status.diacritics': 'Đúng trừ dấu', 'status.language': 'Lỗi ngôn ngữ', 'status.unparsed': 'Không đọc được', 'status.noanswer': 'Không có câu trả lời',
      'status.invalid': 'Sai định dạng yêu cầu', 'status.unscored': 'Không có đáp án',
      'flag.differ': 'official ≠ fair', 'flag.diacritics': 'chỉ sai dấu', 'flag.lang': 'trả lời bằng {lang}', 'flag.leak': 'chữ viết: {script}',
      'flag.unparsed': 'không đọc được', 'flag.cut': 'bị cắt ở max_tokens', 'flag.notCompliant': 'bỏ qua ràng buộc', 'flag.error': 'gọi lỗi', 'flag.missing': 'chưa trả lời',
      'flag.invalid': 'sai định dạng yêu cầu', 'flag.unscored': 'không có đáp án',
      'why.0': 'official và fair khác nhau', 'why.1': 'đúng trừ dấu', 'why.2': 'ngôn ngữ trả lời: {lang}',
      'why.3': 'không có đáp án; sai định dạng yêu cầu', 'why.4': 'không có đáp án: cần người đọc đánh giá', 'why.5': 'bị chấm sai', 'why.6': 'được chấm đúng',
      'unscored': 'không chấm điểm', 'unscored.long': 'không chấm điểm (đáp án được giữ kín)',
      'unscored.note': 'Đáp án được giữ kín nên không câu nào ở đây được chấm điểm. Những gì không cần đáp án vẫn được đo: số câu trả lời, câu đóng có đọc được và đúng định dạng yêu cầu không (Có/Không, một chữ cái, khoảng thời gian {"start", "end"}), ngôn ngữ của câu trả lời văn bản, câu bị cắt và tốc độ. Người bản ngữ đánh giá các câu trả lời ở trang Duyệt.',
      'unscored.partial': '{scored}/{items} câu được chấm; {unscored} câu không có đáp án, chỉ được đo',
      'unscored.items': 'Không có đáp án', 'unscored.sub': 'được đo, không chấm', 'lb.read': '{pct}% đọc được',
      'run.closedParsed': 'Câu đóng đọc được', 'run.closedValid': 'Câu đóng đúng định dạng', 'run.asAsked': 'Đúng ngôn ngữ được hỏi',
      'run.valid': 'Đúng định dạng', 'run.scored': 'Được chấm', 'h.invalid': 'Sai định dạng yêu cầu',
      'run.readerRight': 'Người bản ngữ đã duyệt {reviewed} câu; người duyệt cho rằng {right}/{judged} câu không có đáp án là đúng ({rate}).',
      'rv.readerRight': 'không có đáp án, được cho là đúng: {right}/{judged} ({rate})',
      'item.noRef': 'Không có đáp án: người bản ngữ đánh giá câu trả lời này ở trang Duyệt.',
      'item.clip': 'video', 'item.noClip': 'thiếu video', 'item.video': 'Video của câu hỏi',
      'item.clipMissing': 'Không tìm thấy video trong thư mục media của bộ đánh giá: {path}',
      'item.clipUnplayable': 'Trình duyệt không phát được video này (do codec, thường là MPEG-4 Part 2); máy chủ mô hình vẫn đọc được.', 'item.download': 'Tải video về',
      'cmp.unscored': 'Bộ đánh giá không có đáp án', 'cmp.unscoredNote': 'Không có điểm theo cặp: các số đo không cần đáp án, A → B.',
      'item.noMedia': 'Câu này không có ảnh hay video.', 'item.prompt': 'Prompt đã gửi', 'item.review': 'Người bản ngữ duyệt',
      'item.ladder': 'Câu trả lời này sau từng bước chuẩn hoá', 'item.details': 'Chi tiết', 'item.image': 'Ảnh của câu hỏi',
      'd.task': 'loại câu hỏi', 'd.latency': 'độ trễ', 'd.tokens': 'token vào / ra', 'd.finish': 'lý do kết thúc', 'd.compliant': 'ràng buộc được áp dụng',
      'd.reasoning': 'số ký tự suy luận', 'd.langs': 'ngôn ngữ (đáp án / câu trả lời)', 'd.untranslated': 'từ chưa dịch', 'd.model': 'mô hình', 'd.error': 'lỗi',
      'cmp.title': 'So sánh hai lần chạy',
      'cmp.sub': 'B so với A trên những câu cả hai cùng trả lời, theo từng bộ đánh giá: mức thay đổi điểm fair theo cặp, khoảng tin cậy 95%, p và kết luận. “Chưa có bằng chứng thay đổi” nghĩa là nhiễu, dù chênh bao nhiêu điểm.',
      'cmp.needTwo': 'Cần hai lần chạy đã chấm điểm để so sánh.', 'cmp.noCommon': 'Hai lần chạy này không có câu chung nào đã chấm.', 'cmp.swap': 'Đổi A và B',
      'cmp.items': 'Số câu ghép cặp', 'cmp.change': 'Thay đổi, B − A', 'cmp.interval': 'Khoảng tin cậy 95%', 'cmp.verdict': 'Kết luận',
      'cmp.detectable': 'Phát hiện được', 'cmp.flips': 'Các câu đổi kết quả', 'cmp.flipsNote': 'Một câu được tính là đúng khi điểm fair từ {right} trở lên. Bấm vào một câu để mở lần chạy trả lời sai câu đó.',
      'cmp.a2b': 'A đúng → B sai', 'cmp.b2a': 'B đúng → A sai', 'cmp.shown': 'hiển thị {shown}/{total}', 'cmp.noFlips': 'không có',
      'cmp.subset': 'A có {a}, B có {b}', 'cmp.plot': 'mức thay đổi và khoảng tin cậy',
      'cmp.settings': 'Hai lần chạy này không được sinh với cùng thiết lập, nên thay đổi có thể đến từ thiết lập chứ không phải mô hình:',
      'bm.title': 'Bộ đánh giá', 'bm.sub': 'Mọi thư mục bộ đánh giá trong --bench hoặc được một lần chạy sử dụng.',
      'bm.empty': 'Không tìm thấy thư mục bộ đánh giá nào. Hãy chạy máy chủ với --bench <thư mục>.',
      'bm.source': 'Nguồn', 'bm.licence': 'Giấy phép', 'bm.metrics': 'Thước đo', 'bm.official': 'Cách chấm chính thức', 'bm.splits': 'Tập con',
      'bm.usedBy': 'Dùng trong', 'bm.path': 'Thư mục', 'bm.textOnly': 'chỉ có văn bản: dùng cho census và power, không chạy được', 'bm.notes': 'Ghi chú', 'bm.notListed': 'không nằm trong --bench',
      'bm.censusRun': 'Census', 'bm.censusNote': 'Đáp án được viết theo những cách nào, và điều đó làm mất bao nhiêu điểm khi chấm khớp tuyệt đối, trước khi mô hình trả lời câu nào.',
      'bm.power': 'Mỗi bộ phát hiện được thay đổi lớn đến đâu',
      'bm.powerNote': 'Khoảng tin cậy 95% của một lần chạy ở độ chính xác 50%, và thay đổi nhỏ nhất mà phép so sánh theo cặp phát hiện được 80% số lần khi 10% hoặc 25% số câu cho kết quả khác nhau giữa hai lần chạy.',
      'bm.powerN': 'Kích thước bộ dữ liệu riêng', 'bm.powerApply': 'Cập nhật', 'bm.oneRun': '±95%, một lần chạy', 'bm.det10': 'phát hiện được, 10% khác nhau',
      'bm.det25': 'phát hiện được, 25% khác nhau', 'bm.set': 'Bộ', 'bm.split': 'Tập con', 'bm.power1': 'Power',
      'cen.textItems': 'Câu dạng văn bản', 'cen.answers': 'Đáp án', 'cen.nonNfc': 'Câu có Unicode tổ hợp (NFD)', 'cen.clash': 'Câu hỏi và đáp án viết một từ khác nhau',
      'cen.invalid': 'Token không phải âm tiết tiếng Việt', 'cen.kind': 'Kiểu khác biệt', 'cen.words': 'Từ viết hai cách',
      'cen.using': 'Câu dùng các từ đó', 'cen.lost': 'Câu mất điểm, tối thiểu', 'cen.share': 'Tỉ lệ', 'col.items': 'Số câu', 'run.thinkingDefault': 'mặc định',
      'cen.tone': 'vị trí dấu thanh (hòa / hoà)', 'cen.iy': 'i / y (kỹ / kĩ)', 'cen.nfc': 'Unicode tổ hợp', 'cen.any': 'bất kỳ cách viết nào',
      'cen.top': 'Những từ được viết cả hai cách', 'cen.clashes': 'Câu hỏi và đáp án viết khác nhau', 'cen.none': 'không có',
      'new.title': 'Chạy mới',
      'new.sub': 'Cho một mô hình trả lời các bộ đánh giá qua endpoint tương thích OpenAI, rồi chấm điểm. Trang này gọi các hàm Python của vieval và không bao giờ chạy lệnh shell. Trang chỉ gọi các endpoint mà máy chủ đã đăng ký (key nằm trên máy chủ) hoặc một địa chỉ trên chính máy này (không kèm key).',
      'new.server': 'Địa chỉ máy chủ', 'new.endpoint': 'Endpoint', 'new.local': 'Một máy chủ trên chính máy này (nhập địa chỉ)',
      'new.localHint': 'Chỉ địa chỉ trên chính máy này (localhost, 127.0.0.1): người vận hành đăng ký các endpoint khác bằng --endpoint NAME=URL.',
      'new.keyed': 'key trên máy chủ', 'new.loadModels': 'Tải danh sách mô hình', 'new.model': 'Mô hình', 'new.firstModel': 'mô hình đầu tiên của máy chủ',
      'new.modelsLoaded': 'máy chủ phục vụ {n} mô hình', 'new.modelLoaded1': 'máy chủ phục vụ 1 mô hình', 'new.so': 'Structured outputs', 'new.thinking': 'Thinking', 'new.default': 'mặc định (không gửi gì)',
      'new.on': 'bật', 'new.off': 'tắt', 'new.lang': 'Ngôn ngữ của prompt', 'new.limit': 'Số câu mỗi bộ',
      'new.limitHint': 'Để trống: tất cả. Luôn lấy cùng một tập con theo seed, nên các lần chạy so được với nhau từng câu một.', 'new.benchmarks': 'Bộ đánh giá',
      'new.name': 'Tên lần chạy', 'new.nameHint': 'Chữ, số, . _ -. Trùng tên với một lần chạy cũ của cùng mô hình thì lần đó được chạy tiếp.',
      'new.advanced': 'Nâng cao', 'new.workers': 'Số yêu cầu song song', 'new.timeout': 'Thời gian chờ, giây', 'new.seed': 'Seed',
      'new.start': 'Bắt đầu chạy', 'new.doctor': 'Kiểm tra endpoint', 'new.doctorNote': 'Vài yêu cầu nhanh cho biết endpoint hỗ trợ những gì, trước khi chạy lâu.',
      'new.doctorRunning': 'Đang kiểm tra endpoint…', 'new.jobs': 'Các lần chạy bắt đầu từ trang này', 'new.noJobs': 'Chưa có.',
      'new.pickBench': 'Hãy chọn ít nhất một bộ đánh giá.', 'new.noBench': 'Không có bộ đánh giá nào để chạy: hãy chạy máy chủ với --bench <thư mục>.',
      'job.progress': 'đã trả lời {answered}/{total}, {errors} lỗi', 'job.scoring': 'đang chấm điểm', 'job.stop': 'Dừng', 'job.open': 'Mở lần chạy',
      'rv.title': 'Duyệt: {run}',
      'rv.sub': 'Người bản ngữ kiểm tra điểm tự động, hoặc đánh giá câu trả lời không có đáp án, những câu đáng xem nhất trước (cùng thứ tự với `vieval review`). Phím tắt: 1 Đúng, 2 Sai, 3 Khó hiểu, ← → để chuyển câu, k để phát hoặc dừng video.',
      'rv.unreviewed': 'Câu chưa duyệt trước', 'rv.progress': 'Đã duyệt {done}/{total}',
      'rv.agreement': 'người duyệt đồng ý với điểm fair ở {agree}/{judged} câu ({rate})', 'rv.hraw': 'người duyệt nói đúng, máy chấm sai: {n}',
      'rv.hwar': 'người duyệt nói sai, máy chấm đúng: {n}', 'rv.unclear': 'khó hiểu: {n}', 'rv.note': 'Ghi chú (không bắt buộc)', 'rv.clear': 'Xoá',
      'rv.done': 'Đã duyệt hết các câu ở đây.', 'rv.empty': 'Không có câu đã trả lời nào để duyệt.', 'rv.auto': 'Điểm tự động', 'rv.why': 'Lý do được chọn',
      'rv.position': 'Câu {i}/{n}', 'rv.right': 'đúng', 'rv.wrong': 'sai', 'rv.unclearHint': 'khó hiểu', 'rv.back': 'Về lần chạy',
      'rv.unreadable': 'Không đọc được review.json: hãy sửa hoặc chuyển tệp đó đi trước khi duyệt tiếp.',
      'card.title': 'Thẻ tiến độ', 'card.sub': 'Markdown cho tài liệu theo dõi chung của đội: lần chạy mới nhất so với lần trước đó.',
      'card.baseline': 'Mốc so sánh', 'card.latest': 'Mới nhất', 'card.preview': 'Xem trước', 'card.none': 'Chưa có lần chạy nào được chấm điểm.', 'card.alone': 'không có (lần chạy đầu)',
      'foot': 'vieval {version} · lần chạy trong {dir}',
    },
  };
  let LANG = store.get('lang', /^vi\b/i.test(navigator.language || '') ? 'vi' : 'en');
  if (!I18N[LANG]) LANG = 'en';

  function t(key, vars) {
    let s = I18N[LANG][key];
    if (s === undefined) s = I18N.en[key] !== undefined ? I18N.en[key] : key;
    if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (vars[k] !== undefined && vars[k] !== null ? String(vars[k]) : m));
    return s;
  }

  // --- DOM --------------------------------------------------------------------------------------
  function add(el, kids) {
    for (const k of kids.flat(Infinity)) {
      if (k === null || k === undefined || k === false) continue;
      el.appendChild(k instanceof Node ? k : document.createTextNode(String(k)));
    }
    return el;
  }
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'style') Object.assign(el.style, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : String(v));
    }
    return add(el, kids);
  }
  const SVGNS = 'http://www.w3.org/2000/svg';
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    return add(el, kids);
  }
  const enc = encodeURIComponent;

  // --- numbers and dates ------------------------------------------------------------------------
  const isNum = (x) => typeof x === 'number' && isFinite(x);
  const pct = (x, d = 1) => (isNum(x) ? (100 * x).toFixed(d) : '–');
  const signed = (x, d = 1) => (isNum(x) ? (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(100 * x).toFixed(d) : '–');
  const pad = (n) => String(n).padStart(2, '0');
  function when(iso) {
    if (!iso) return '–';
    const d = new Date(iso);
    if (isNaN(d)) return String(iso);
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }
  const slug = (x) => String(x || '').toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^[-._]+|[-._]+$/g, '').slice(0, 60) || 'run';
  const runTime = (r) => String(r.finished || r.started || '');

  // --- the server -------------------------------------------------------------------------------
  async function api(path, body) {
    // The session cookie the server set when the page was opened with its token rides along by itself.
    const opts = { headers: { Accept: 'application/json' }, cache: 'no-store', credentials: 'same-origin' };
    if (body !== undefined) {
      opts.method = 'POST';
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    let res;
    try { res = await fetch(path, opts); } catch (e) { throw new Error(t('err.network')); }
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const err = new Error((data && data.error) || `${res.status} ${res.statusText}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  // --- small pieces -----------------------------------------------------------------------------
  const pill = (text, kind) => h('span', { class: 'pill' + (kind ? ' ' + kind : '') }, text);
  const chip = (text, kind) => h('span', { class: 'chip' + (kind ? ' ' + kind : '') }, text);
  function statusPill(st) {
    const kind = st === 'done' ? 'ok' : ACTIVE.includes(st) ? 'live' : ['failed', 'incomplete', 'newer'].includes(st) ? 'strong' : '';
    return pill(t('st.' + st), kind);
  }
  function verdictPill(v) {
    return pill((v === 'better' ? '▲ ' : v === 'worse' ? '▼ ' : '') + t('verdict.' + v), v === 'better' ? 'ok' : v === 'worse' ? 'strong' : '');
  }
  const empty = (text) => h('div', { class: 'empty' }, text);
  function errorBox(e) {
    const msg = e && e.status === 401 ? t('err.token') : (e && e.message) || String(e);
    return h('div', { class: 'error', role: 'alert' }, h('b', null, t('error')), ' ', msg);
  }
  function pageHead(title, sub, ...actions) {
    return h('div', { class: 'page-head' },
      h('div', { class: 'ph-text' }, h('h1', null, title), sub ? h('p', { class: 'sub' }, sub) : null),
      actions.length ? h('div', { class: 'ph-actions' }, actions) : null);
  }
  function field(label, value, cls) {
    return h('div', { class: 'field' }, h('div', { class: 'lbl' }, label), h('div', { class: 'v' + (cls ? ' ' + cls : '') }, value));
  }
  function kv(label, value) { return [h('dt', null, label), h('dd', null, value === null || value === undefined || value === '' ? '–' : value)]; }
  function row(label, control, hint) {
    const target = control.matches('input, select, textarea') ? control : control.querySelector('input[id], select[id], textarea[id]');
    return h('div', { class: 'frow' }, h('label', { class: 'flabel', for: target ? target.id : null }, label), control, hint ? h('div', { class: 'hint' }, hint) : null);
  }
  function linkify(text) {
    if (!text) return '–';
    const out = [];
    const re = /https?:\/\/[^\s)]+/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) out.push(text.slice(last, m.index));
      out.push(h('a', { href: m[0], target: '_blank', rel: 'noopener noreferrer' }, m[0]));
      last = re.lastIndex;
    }
    if (last < text.length) out.push(text.slice(last));
    return h('span', null, out);
  }
  // "org/model-name" breaks after the slash, never inside a name.
  const breakable = (text) => String(text).split('/').map((part, i, all) => [h('span', { class: 'nowrap' }, part + (i < all.length - 1 ? '/' : '')), i < all.length - 1 ? h('wbr') : null]);
  // A clip's thumbnail: a placeholder (▶ clip) under the clip's own frame at 0.5 s, which the browser
  // fetches with a byte-range request; a clip that fails to load leaves the placeholder.
  function thumbEl(it) {
    if (it.images && it.images.length) return h('img', { src: it.images[0], alt: '', loading: 'lazy', decoding: 'async' });
    if (!it.video) return h('div', { class: 'ph' }, '—');
    const ph = h('div', { class: 'ph clip' }, h('span', { 'aria-hidden': 'true' }, '▶'), h('small', null, it.video_missing ? t('item.noClip') : t('item.clip')));
    if (it.video_missing) return ph;
    const v = h('video', { src: it.video + '#t=0.5', muted: true, preload: 'metadata', playsinline: true, tabindex: '-1', 'aria-hidden': 'true' });
    v.muted = true;
    v.addEventListener('error', () => v.remove());
    return h('div', { class: 'vthumb' }, ph, v, h('span', { class: 'badge', 'aria-hidden': 'true' }, '▶'));
  }
  function refText(it) {
    const answers = it.answers || [];
    if (it.task === 'choice' && it.choices && answers.length) {
      const opt = it.choices[answers[0]];
      return opt ? `${answers[0]} · ${opt}` : answers[0];
    }
    return answers.join(' | ') || '–';
  }
  function answerText(it, which) {
    const pred = which ? it[which + '_answer'] : it.prediction;
    const err = which ? it[which + '_error'] : it.error;
    if (pred !== null && pred !== undefined) return pred === '' ? '""' : pred;
    return err ? `${t('noAnswer')}: ${err}` : t('noAnswer');
  }
  const whyText = (it) => t('why.' + it.rank, { lang: t('langname.' + (it.lang_answer || 'short')) });
  function flagChips(it) {
    const out = [];
    if (isNum(it.official) && isNum(it.fair) && Math.abs(it.official - it.fair) > 1e-9) out.push(chip(t('flag.differ'), 'hot'));
    if (it.diacritic_only) out.push(chip(t('flag.diacritics'), 'hot'));
    if (it.lang_ref === 'vi' && ['mixed', 'en', 'other'].includes(it.lang_answer)) out.push(chip(t('flag.lang', { lang: t('langname.' + it.lang_answer) })));
    (it.leaks || []).forEach((l) => out.push(chip(t('flag.leak', { script: l }))));
    if (it.answered && it.parsed === false) out.push(chip(t('flag.unparsed')));
    else if (it.answered && it.valid === false) out.push(chip(t('flag.invalid')));
    if (it.scored === false) out.push(chip(t('flag.unscored')));
    if (it.finish_reason === 'length') out.push(chip(t('flag.cut')));
    if (it.compliant === false) out.push(chip(t('flag.notCompliant')));
    if (!it.answered) out.push(chip(it.error ? t('flag.error') : t('flag.missing')));
    return out;
  }
  function mediaBlock(d) {
    const box = h('div', { class: 'media-full' });
    (d.images || []).forEach((u) => box.append(h('a', { href: u, target: '_blank', rel: 'noopener' }, h('img', { src: u, alt: t('item.image') }))));
    if (d.video && d.video_missing) box.append(h('div', { class: 'media-missing' }, t('item.clipMissing', { path: d.video_path || d.video })));
    else if (d.video) {
      // A codec the browser can't decode (MPEG-4 Part 2, say) fails here though a model server reads it.
      const v = h('video', { src: d.video, controls: true, preload: 'metadata', playsinline: true, 'aria-label': t('item.video') });
      v.addEventListener('error', () => v.replaceWith(h('div', { class: 'media-missing' }, t('item.clipUnplayable'), ' ',
        h('a', { href: d.video, download: (d.video_path || 'clip.mp4').split('/').pop() }, t('item.download')))));
      box.append(v);
    }
    if (!(d.images || []).length && !d.video) box.append(empty(t('item.noMedia')));
    return box;
  }
  function choicesList(d) {
    if (!d.choices || !Object.keys(d.choices).length) return null;
    return field(t('choices'), h('ol', { class: 'choices' }, Object.entries(d.choices).map(([k, v]) =>
      h('li', { class: (d.answers || []).includes(k) ? 'gold' : null }, h('b', null, k), v || ''))));
  }
  function refsBlock(d) {
    const answers = d.answers || [];
    if (d.task === 'choice') return refText(d);
    return answers.length > 1 ? h('ul', { class: 'refs' }, answers.map((a) => h('li', null, a))) : (answers[0] || '–');
  }
  async function copyText(text, btn, area) {
    let ok = false;
    try {
      if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); ok = true; }
    } catch (e) { ok = false; }
    if (!ok && area) {
      area.focus();
      area.select();
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    }
    btn.textContent = ok ? t('copied') : t('copyFailed');
    setTimeout(() => { btn.textContent = t('copy'); }, 1800);
  }

  // --- dialog -----------------------------------------------------------------------------------
  let modalKeys = {};
  let modalSeq = 0;
  function openModal(title, body, nav, keys) {
    modalKeys = keys || {};
    const close = h('button', { class: 'btn icon', type: 'button', onclick: closeModal, 'aria-label': t('close'), title: t('close') + ' (Esc)' }, '✕');
    $modal.replaceChildren(h('div', { class: 'dialog', role: 'dialog', 'aria-modal': 'true', 'aria-label': title },
      h('div', { class: 'dialog-head' }, h('div', { class: 'dialog-title' }, title), nav || null, close), body));
    if ($modal.hidden) { $modal.hidden = false; document.body.classList.add('noscroll'); }
    close.focus({ preventScroll: true });
  }
  function closeModal() {
    if ($modal.hidden) return;
    modalSeq++;
    $modal.hidden = true;
    $modal.replaceChildren();
    modalKeys = {};
    document.body.classList.remove('noscroll');
  }
  $modal.addEventListener('click', (e) => { if (e.target === $modal) closeModal(); });
  document.addEventListener('keydown', (e) => {
    if ($modal.hidden) return;
    if (e.key === 'Escape') { e.preventDefault(); closeModal(); } else if (modalKeys[e.key] && !e.target.closest('input, textarea, select')) { e.preventDefault(); modalKeys[e.key](); }
  });
  function lightbox(url, title) {
    openModal(title || '', h('div', { class: 'lightbox' }, h('img', { src: url, alt: t('item.image') })));
  }

  // One item of a run, full size: everything the scorer knew about it.
  async function openItem(run, list, index) {
    const it = list[index];
    const my = ++modalSeq;
    const go = (j) => () => openItem(run, list, j);
    const nav = list.length > 1 ? h('div', { class: 'dialog-nav' },
      h('button', { class: 'btn small', type: 'button', disabled: index <= 0, onclick: go(index - 1), 'aria-label': t('prev') }, '‹'),
      h('span', { class: 'muted small' }, `${index + 1} / ${list.length}`),
      h('button', { class: 'btn small', type: 'button', disabled: index >= list.length - 1, onclick: go(index + 1), 'aria-label': t('next') }, '›')) : null;
    const body = h('div', { class: 'dialog-body single' }, h('div', { class: 'loading' }, t('loading')));
    openModal(`${run} · ${it.id}`, body, nav, { ArrowLeft: index > 0 ? go(index - 1) : null, ArrowRight: index < list.length - 1 ? go(index + 1) : null });
    modalSeq = my;
    let d;
    try { d = await api(`/api/runs/${enc(run)}/item?bench=${enc(it.benchmark)}&id=${enc(it.id)}`); } catch (e) { if (my === modalSeq) body.replaceChildren(errorBox(e)); return; }
    if (my !== modalSeq) return;
    body.className = 'dialog-body';
    body.replaceChildren(mediaBlock(d), itemDetail(d));
  }
  function ladderTable(ladder) {
    const metrics = Object.keys(ladder || {});
    if (!metrics.length) return null;
    const cols = [...RUNGS, 'fold'];
    return h('details', null, h('summary', null, t('item.ladder')), h('div', { class: 'scroll', style: { marginTop: '8px' } },
      h('table', { class: 'data compact' },
        h('thead', null, h('tr', null, h('th', null, ''), cols.map((c) => h('th', { class: 'num' }, t('rung.' + c))))),
        h('tbody', null, metrics.map((m) => h('tr', null, h('td', { class: 'mono' }, m), cols.map((c) => h('td', { class: 'num' }, pct(ladder[m][c], 0)))))))));
  }
  function itemDetail(d) {
    const yn = (v) => (v === true ? t('yes') : v === false ? t('no') : '–');
    const facts = h('dl', { class: 'kv' },
      kv(t('d.task'), d.task), kv(t('d.model'), d.model),
      kv(t('d.latency'), isNum(d.latency_s) ? d.latency_s.toFixed(2) + ' s' : '–'),
      kv(t('d.tokens'), `${d.prompt_tokens ?? '–'} / ${d.completion_tokens ?? '–'}`),
      kv(t('d.finish'), d.finish_reason), kv(t('d.compliant'), yn(d.compliant)),
      d.reasoning_chars ? kv(t('d.reasoning'), d.reasoning_chars) : null,
      kv(t('d.langs'), `${d.lang_ref ? t('langname.' + d.lang_ref) : '–'} / ${d.lang_answer ? t('langname.' + d.lang_answer) : '–'}`),
      d.untranslated && d.untranslated.length ? kv(t('d.untranslated'), d.untranslated.join(', ')) : null,
      d.error ? kv(t('d.error'), d.error) : null,
      Object.entries(d.meta || {}).map(([k, v]) => kv(k, String(v))));
    return h('div', { class: 'detail' },
      field(t('question'), d.question || '–', 'big'),
      choicesList(d),
      field(t('reference'), refsBlock(d)),
      field(t('answer'), h('div', { class: 'answer-text' + (d.answered ? '' : ' muted') }, answerText(d))),
      d.scored === false ? h('div', { class: 'banner' }, t('item.noRef')) : h('div', { class: 'scores' },
        h('div', { class: 'kpi' }, h('div', { class: 'l' }, t('fair')), h('div', { class: 'v main' }, pct(d.fair, 0))),
        h('div', { class: 'kpi' }, h('div', { class: 'l' }, t('official')), h('div', { class: 'v' }, pct(d.official, 0)))),
      h('div', null, flagChips(d), d.answered ? chip(whyText(d)) : null),
      d.review && d.review.verdict ? field(t('item.review'), `${{ dung: 'Đúng', sai: 'Sai', kho_hieu: 'Khó hiểu' }[d.review.verdict]}${d.review.note ? ' · ' + d.review.note : ''}`) : null,
      ladderTable(d.ladder),
      h('details', null, h('summary', null, t('item.details')), facts),
      d.prompt ? h('details', null, h('summary', null, t('item.prompt')), h('pre', { class: 'prompt' }, d.prompt)) : null);
  }

  // A background job (a run or a scoring), polled until it ends.
  function jobBox(job, onDone) {
    const bar = h('i');
    const count = h('span', { class: 'count' });
    const msg = h('div', { class: 'msg' });
    const link = h('a', { href: `#/run/${enc(job.run)}`, hidden: true }, t('job.open') + ' →');
    let pillEl = statusPill(job.status);
    const stop = h('button', { class: 'btn small', type: 'button' }, t('job.stop'));
    stop.addEventListener('click', async () => {
      stop.disabled = true;
      try { paint((await api(`/api/jobs/${enc(job.id)}/stop`, {})).job); } catch (e) { msg.textContent = e.message; }
    });
    const box = h('div', { class: 'card job', 'aria-live': 'polite' },
      h('div', { class: 'job-head' }, h('b', null, job.run), pillEl, count, h('span', { class: 'spacer' }), link, stop),
      h('div', { class: 'bar' }, bar), msg);
    function paint(j) {
      const done = j.answered + j.errors;
      const frac = j.status === 'done' ? 1 : j.total ? done / j.total : 0;
      bar.style.width = (100 * Math.min(1, frac)).toFixed(1) + '%';
      count.textContent = j.kind === 'run' ? t('job.progress', { answered: j.answered, total: j.total, errors: j.errors }) : t('job.scoring');
      const p = statusPill(j.status);
      pillEl.replaceWith(p);
      pillEl = p;
      msg.textContent = j.message || (ACTIVE.includes(j.status) && j.log && j.log.length ? j.log[j.log.length - 1].trim() : '');
      stop.hidden = !(j.kind === 'run' && ['queued', 'running'].includes(j.status));
      link.hidden = !(j.status === 'done' || done > 0);
    }
    paint(job);
    let timer = null;
    let gone = false;
    async function tick() {
      try {
        const { job: j } = await api(`/api/jobs/${enc(job.id)}`);
        if (gone) return;
        paint(j);
        if (!ACTIVE.includes(j.status)) { if (onDone) onDone(j); return; }
      } catch (e) { msg.textContent = e.message; }
      if (!gone) timer = setTimeout(tick, 1000);
    }
    if (ACTIVE.includes(job.status)) timer = setTimeout(tick, 700);
    onLeave(() => { gone = true; clearTimeout(timer); });
    return box;
  }

  // --- why items have no answer -----------------------------------------------------------------------
  // [kind, count] pairs, largest first: the failed calls by error_kind (media: the clip or image is not on
  // this machine), then the items never asked, or, for a run imported from Gym, the items with no rollout.
  const GAP_KINDS = ['media', 'request', 'transport', 'response', 'refused', 'local'];
  function gapParts(v, source) {
    const counts = new Map();
    const add = (k, n) => { if (n > 0) counts.set(k, (counts.get(k) || 0) + n); };
    let known = 0;
    for (const [kind, n] of Object.entries((v && v.error_kinds) || {})) {
      add(GAP_KINDS.includes(kind) ? kind : 'other', n);
      known += n;
    }
    add('other', ((v && v.errors) || 0) - known);
    add(source === 'nemo-gym' ? 'noRollout' : 'notAsked', (v && v.missing) || 0);
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }
  const gapText = (parts) => parts.map(([k, n]) => t('gap.' + k, { n })).join(', ');

  // --- the leaderboard --------------------------------------------------------------------------
  function scoreCell(v, range, col, source) {
    if (v && v.unscored) {
      const m = v.measures || {};
      const tip = `${col.title}\n${t('unscored.long')}\n${m.answered}/${m.items} ${t('answered')}` +
        (isNum(m.parsed) ? ` · ${t('run.closedParsed')} ${pct(m.parsed)}%` : '') + (isNum(m.as_asked) ? ` · ${t('run.asAsked')} ${pct(m.as_asked)}%` : '');
      return h('td', { class: 'score unscored', title: tip }, h('div', { class: 'fair' }, t('unscored')),
        h('div', { class: 'ci' }, `${m.answered ?? '–'}/${m.items ?? '–'}` + (isNum(m.parsed) ? ` · ${t('lb.read', { pct: pct(m.parsed, 0) })}` : '')));
    }
    const why = v && v.status === 'incomplete' ? gapText(gapParts(v, source)) : '';
    if (v && !isNum(v.fair) && v.status === 'incomplete') {
      return h('td', { class: 'score none', title: `${col.title}\n${why}` },
        h('div', { class: 'ci gap' }, t('lb.incomplete', { answered: v.answered, items: v.items })), why ? h('div', { class: 'ci why' }, why) : null);
    }
    if (!v || !isNum(v.fair)) return h('td', { class: 'score none' }, '–');
    const [lo, hi] = range;
    const k = hi - lo > 1e-9 ? (v.fair - lo) / (hi - lo) : 0.2;      // one run in the column: nothing to compare
    const gap = v.status === 'incomplete' ? t('lb.incomplete', { answered: v.answered, items: v.items }) : null;
    const tip = `${col.title}\n${t('fair')} ${pct(v.fair)} [${pct(v.fair_low)}–${pct(v.fair_high)}] · ${t('official')} ${pct(v.official)}\n` +
      `${v.answered}/${v.items} ${t('answered')}` + (v.errors ? `, ${v.errors} ${t('errors')}` : '') + (gap ? `\n${gap}` : '') + (why ? `: ${why}` : '');
    return h('td', { class: 'score', title: tip, style: { backgroundColor: `rgba(118, 185, 0, ${(0.04 + 0.38 * k).toFixed(3)})` } },
      h('div', { class: 'fair' }, pct(v.fair), h('span', { class: 'off', title: t('official') }, pct(v.official))),
      h('div', { class: 'ci' }, `${pct(v.fair_low, 0)}–${pct(v.fair_high, 0)} · n ${isNum(v.scored_items) && v.scored_items < v.items ? `${v.scored_items}/${v.items}` : v.items}`),
      gap ? h('div', { class: 'ci gap' }, gap) : null, why ? h('div', { class: 'ci why' }, why) : null);
  }

  async function pageLeaderboard(view, ctx) {
    const data = await api('/api/leaderboard');
    if (!ctx.alive()) return;
    const runs = data.runs, cols = data.benchmarks;
    const picked = [];
    const byName = Object.fromEntries(runs.map((r) => [r.name, r]));
    const ordered = () => picked.slice().sort((a, b) => runTime(byName[a]).localeCompare(runTime(byName[b])));
    const hint = h('span', { class: 'muted small' }, t('lb.pick'));
    const cardBtn = h('button', { class: 'btn', type: 'button', disabled: true }, t('nav.card'));
    const cmpBtn = h('button', { class: 'btn primary', type: 'button', disabled: true }, t('lb.compare'));
    cmpBtn.addEventListener('click', () => { const [a, b] = ordered(); location.hash = `#/compare/${enc(a)}/${enc(b)}`; });
    cardBtn.addEventListener('click', () => { const [a, b] = ordered(); location.hash = `#/card/${enc(a)}/${enc(b)}`; });
    view.append(pageHead(t('lb.title'), t('lb.sub', { runs: runs.length, benches: cols.length }), hint, cardBtn, cmpBtn));
    if (!runs.length) { view.append(empty(t('lb.empty', { dir: data.runs_dir }))); return; }
    const ranges = {};
    for (const c of cols) {
      const vals = runs.map((r) => (r.benchmarks[c.name] || {}).fair).filter(isNum);
      ranges[c.name] = vals.length ? [Math.min(...vals), Math.max(...vals)] : [0, 1];
    }
    let sort = { key: 'finished', dir: -1 };
    try { sort = JSON.parse(store.get('lb.sort', '')) || sort; } catch (e) { /* keep the default */ }
    const table = h('table', { class: 'data lb' });
    view.append(h('div', { class: 'scroll' }, table));
    const value = (r, key) => (key === 'finished' ? runTime(r) : key.startsWith('b:') ? (r.benchmarks[key.slice(2)] || {}).fair : r[key]);
    function render() {
      const rows = runs.slice().sort((a, b) => {
        const va = value(a, sort.key), vb = value(b, sort.key);
        const na = va === undefined || va === null || va === '', nb = vb === undefined || vb === null || vb === '';
        if (na || nb) return na === nb ? 0 : na ? 1 : -1;
        return (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))) * sort.dir;
      });
      const th = (key, label, cls, title) => {
        const on = sort.key === key;
        return h('th', {
          class: 'sortable' + (cls ? ' ' + cls : ''), title: title || null, tabindex: 0,
          'aria-sort': on ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none',
          onclick: () => {
            sort = { key, dir: on ? -sort.dir : (key === 'finished' || key.startsWith('b:') ? -1 : 1) };
            store.set('lb.sort', JSON.stringify(sort));
            render();
          },
          onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.currentTarget.click(); } },
        }, label, h('span', { class: 'arrow', 'aria-hidden': 'true' }, on ? (sort.dir > 0 ? '▲' : '▼') : ''));
      };
      const head = h('tr', null, th('name', t('run'), 'run'), th('model', t('model'), 'model'), th('lang', t('lang'), 'lang'),
        th('finished', t('finished'), 'when'),
        cols.map((c) => th('b:' + c.name, h('span', { class: 'colhead' }, c.name,
          h('small', null, runs.every((r) => !r.benchmarks[c.name] || r.benchmarks[c.name].unscored) ? t('unscored') : (c.metric || ''))), 'num', c.title)));
      const body = rows.map((r) => {
        const box = h('input', { type: 'checkbox', checked: picked.includes(r.name), 'aria-label': t('lb.tick', { run: r.name }) });
        box.addEventListener('change', () => {
          const i = picked.indexOf(r.name);
          if (box.checked && i < 0) picked.push(r.name);
          if (!box.checked && i >= 0) picked.splice(i, 1);
          while (picked.length > 2) picked.shift();
          const ok = picked.length === 2;
          cmpBtn.disabled = cardBtn.disabled = !ok;
          hint.textContent = ok ? t('lb.picked', { a: ordered()[0], b: ordered()[1] }) : t('lb.pick');
          render();
        });
        return h('tr', { class: picked.includes(r.name) ? 'picked' : null },
          h('td', { class: 'run' }, h('div', { class: 'runcell' }, box, h('div', null,
            h('a', { href: `#/run/${enc(r.name)}` }, r.name),
            h('div', { class: 'run-sub' }, [r.model, r.lang, when(r.finished || r.started)].filter(Boolean).join(' · ')),
            r.status !== 'done' ? h('div', null, statusPill(r.status)) : null))),
          h('td', { class: 'model' }, r.model ? breakable(r.model) : '–'),
          h('td', { class: 'lang' }, r.lang || '–'),
          h('td', { class: 'when nowrap muted' }, when(r.finished || r.started)),
          cols.map((c) => scoreCell(r.benchmarks[c.name], ranges[c.name], c, r.source)));
      });
      table.replaceChildren(h('thead', null, head), h('tbody', null, body));
    }
    render();
  }

  // --- a run --------------------------------------------------------------------------------------
  function ladderChart(lad) {
    const W = 360, LW = 104, VW = 84, BW = W - LW - VW, RH = 17, GAP = 7;
    const H = (RUNGS.length + 1) * (RH + GAP) + 2;
    const x = (v) => Math.max(0, Math.min(1, v || 0)) * BW;
    const g = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'ladder', role: 'img', 'aria-label': t('run.ladder') });
    [0, 0.5, 1].forEach((v) => g.append(s('line', { x1: LW + x(v), x2: LW + x(v), y1: 0, y2: H, class: 'grid' })));
    const label = (y, text) => s('text', { x: LW - 8, y: y + RH / 2, 'text-anchor': 'end', 'dominant-baseline': 'central' }, text);
    const SEEN = 0.0005;                          // what one decimal of a percentage can show
    RUNGS.forEach((r, i) => {
      const y = i * (RH + GAP) + 1;
      const cur = lad[r] || 0, prev = i ? lad[RUNGS[i - 1]] || 0 : 0, inc = cur - prev;
      g.append(label(y, t('rung.' + r)));
      g.append(s('rect', { x: LW, y, width: x(i ? prev : cur), height: RH, rx: 2, class: i ? 'base' : 'first' }));
      if (i && inc >= SEEN) g.append(s('rect', { x: LW + x(prev), y, width: Math.max(2, x(cur) - x(prev)), height: RH, rx: 2, class: 'inc' }));
      g.append(s('text', { x: W - 2, y: y + RH / 2, class: 'val', 'text-anchor': 'end', 'dominant-baseline': 'central' }, pct(cur),
        i ? s('tspan', { class: inc >= SEEN ? 'up' : 'flat', dx: 5 }, inc >= SEEN ? signed(inc) : '+0.0') : null));
    });
    const y = RUNGS.length * (RH + GAP) + 1;
    const num = lad.number || 0, fold = Math.max(num, lad.fold || 0);
    g.append(label(y, t('rung.fold')));
    g.append(s('rect', { x: LW, y, width: x(num), height: RH, rx: 2, class: 'base' }));
    if (fold - num >= SEEN) g.append(s('rect', { x: LW + x(num), y: y + 0.5, width: Math.max(2, x(fold) - x(num)), height: RH - 1, rx: 2, class: 'fold' }));
    g.append(s('text', { x: W - 2, y: y + RH / 2, class: 'val', 'text-anchor': 'end', 'dominant-baseline': 'central' }, pct(fold),
      s('tspan', { class: fold - num >= SEEN ? 'up' : 'flat', dx: 5 }, fold - num >= SEEN ? signed(fold - num) : '+0.0')));
    return g;
  }
  function ladderPanel(b) {
    const ladders = b.ladders || {};
    const metrics = Object.keys(ladders);
    const p = h('div', { class: 'panel' }, h('h3', null, t('run.ladder')));
    if (!metrics.length) { p.append(h('p', { class: 'muted small' }, t('run.noLadder'))); return p; }
    let metric = metrics.includes(b.primary.metric) ? b.primary.metric : metrics[0];
    const chart = h('div');
    const note = h('p', { class: 'note' });
    const draw = () => { chart.replaceChildren(ladderChart(ladders[metric])); note.textContent = t('run.ladderNote', { metric }); };
    if (metrics.length > 1) {
      const sel = h('select', { class: 'small', 'aria-label': t('bm.metrics') }, metrics.map((m) => h('option', { value: m, selected: m === metric }, m)));
      sel.addEventListener('change', () => { metric = sel.value; draw(); });
      p.append(h('div', { class: 'panel-tools' }, sel));
    }
    draw();
    p.append(chart, note);
    return p;
  }
  function languagePanel(b) {
    const lg = b.language || {};
    const p = h('div', { class: 'panel' }, h('h3', null, t('run.language')));
    const leak = isNum(lg.any_leak) ? h('dl', { class: 'stats' }, h('dt', null, t('run.anyLeak')), h('dd', { class: lg.any_leak > 0 ? 'bad' : null }, pct(lg.any_leak) + '%')) : null;
    if (!lg.checked) { add(p, [h('p', { class: 'muted small' }, t('run.noLanguage')), leak]); return p; }
    const parts = [['vi', lg.vi, 'seg-vi'], ['mixed', lg.mixed, 'seg-mixed'], ['en', lg.en, 'seg-en'], ['other', lg.other_script, 'seg-other']];
    const rest = Math.max(0, 1 - parts.reduce((acc, [, v]) => acc + (v || 0), 0));
    const segs = parts.filter(([, v]) => v > 0).map(([k, v, cls]) => h('i', { class: cls, style: { width: 100 * v + '%' }, title: `${t('langname.' + k)} ${pct(v)}%` }));
    if (rest > 0.0005) segs.push(h('i', { class: 'seg-rest', style: { width: 100 * rest + '%' }, title: `${t('langname.short')} ${pct(rest)}%` }));
    add(p, [h('div', { class: 'muted small' }, t('run.checked', { n: lg.checked })),
      h('div', { class: 'stack', role: 'img', 'aria-label': parts.map(([k, v]) => `${t('langname.' + k)} ${pct(v)}%`).join(', ') }, segs),
      h('div', { class: 'legend' }, parts.map(([k, v, cls]) => h('span', null, h('i', { class: cls }), t('langname.' + k), h('b', null, pct(v) + '%')))),
      h('dl', { class: 'stats', style: { marginTop: '10px' } }, h('dt', null, t('run.untranslated')), h('dd', null, pct(lg.foreign_word_share) + '%')),
      leak]);
    return p;
  }
  function healthPanel(b) {
    const f = b.format || {}, l = b.latency || {};
    const sec = (v) => (isNum(v) ? v.toFixed(2) + ' s' : '–');
    const rows = [[t('h.errors'), b.errors], [t('h.missing'), b.missing], [t('h.unparsed'), f.unparsed], [t('h.invalid'), f.invalid], [t('h.notCompliant'), f.not_compliant],
      [t('h.cut'), f.cut_by_max_tokens], [t('h.p50'), sec(l.p50_s), true], [t('h.p95'), sec(l.p95_s), true], [t('h.tokens'), l.output_tokens_median, true]];
    return h('div', { class: 'panel' }, h('h3', null, t('run.health')),
      h('dl', { class: 'stats' }, rows.map(([k, v, plain]) => [h('dt', null, k), h('dd', { class: !plain && v > 0 ? 'bad' : null }, v === null || v === undefined ? '–' : v)])));
  }
  function taskPanel(b) {
    const tasks = Object.entries(b.by_task || {});
    const share = (x) => (isNum(x) ? pct(x) + '%' : '–');
    return h('div', { class: 'panel' }, h('h3', null, t('run.byTask')), h('div', { class: 'scroll flat' }, h('table', { class: 'data compact' },
      h('thead', null, h('tr', null, h('th', null, t('task')), h('th', { class: 'num' }, t('col.items')), h('th', { class: 'num' }, t('fair')),
        h('th', { class: 'num' }, t('official')), h('th', { class: 'num' }, t('run.parsed')), h('th', { class: 'num' }, t('run.valid')))),
      h('tbody', null, tasks.map(([task, v]) => h('tr', null, h('td', null, task),
        h('td', { class: 'num' }, v.n, isNum(v.scored) && v.scored < v.n ? h('div', { class: 'small muted nowrap' }, `${t('run.scored').toLowerCase()} ${v.scored}`) : null),
        h('td', { class: 'num' }, v.scored === 0 ? t('unscored') : pct(v.fair)),
        h('td', { class: 'num muted' }, pct(v.official)), h('td', { class: 'num muted' }, share(v.parsed)), h('td', { class: 'num muted' }, share(v.valid))))))));
  }
  function slicePanel(b) {
    const p = h('div', { class: 'panel' }, h('h3', null, t('run.byMeta')));
    const slices = b.slices || [];
    if (!slices.length) { p.append(h('p', { class: 'muted small' }, t('run.noMeta'))); return p; }
    let fieldName = slices[0].field;
    const box = h('div');
    const draw = () => {
      const sl = slices.find((x) => x.field === fieldName);
      box.replaceChildren(h('div', { class: 'scroll flat' }, h('table', { class: 'data compact' },
        h('thead', null, h('tr', null, h('th', null, fieldName), h('th', { class: 'num' }, t('col.items')), h('th', { class: 'num' }, t('fair')), h('th', { class: 'num' }, t('official')),
          h('th', { class: 'num' }, t('run.parsed')))),
        h('tbody', null, sl.values.map((v) => h('tr', null, h('td', null, v.value), h('td', { class: 'num' }, v.n),
          h('td', { class: 'num nowrap' }, isNum(v.fair) ? [h('span', { class: 'minibar' }, h('i', { style: { width: 100 * (v.fair || 0) + '%' } })), pct(v.fair)] : '–'),
          h('td', { class: 'num muted' }, pct(v.official)), h('td', { class: 'num muted' }, isNum(v.parsed) ? pct(v.parsed) + '%' : '–')))))));
    };
    if (slices.length > 1) {
      const sel = h('select', { class: 'small', 'aria-label': t('run.field') }, slices.map((x) => h('option', { value: x.field }, x.field)));
      sel.addEventListener('change', () => { fieldName = sel.value; draw(); });
      p.append(h('div', { class: 'panel-tools' }, t('run.field'), sel));
    }
    draw();
    p.append(box, h('p', { class: 'note' }, t('run.sliceNote')));
    return p;
  }
  function kpi(label, value, sub, main) {
    return h('div', { class: 'kpi' }, h('div', { class: 'l' }, label), h('div', { class: 'v' + (main ? ' main' : '') }, value), sub ? h('div', { class: 's' }, sub) : null);
  }
  const isUnscored = (b) => b.references === 'withheld' || (b.items > 0 && b.scored_items === 0);
  function readerLine(tally) {
    if (!tally || !tally.unscored_judged) return null;
    return h('div', { class: 'review-line' }, t('run.readerRight', { reviewed: tally.reviewed, right: tally.unscored_right, judged: tally.unscored_judged,
      rate: isNum(tally.reader_right) ? pct(tally.reader_right, 0) + '%' : '–' }));
  }
  // A benchmark whose references are withheld: no score, the measures that need none.
  function unscoredSection(b, tally) {
    const f = b.format || {}, l = b.latency || {}, lg = b.language || {};
    const share = (x) => (isNum(x) ? pct(x) + '%' : '–');
    return h('section', { class: 'card bench', id: 'b-' + slug(b.benchmark) },
      h('div', { class: 'bench-head' }, h('h2', null, b.title), h('span', { class: 'mono muted' }, `${b.benchmark} · ${b.split}`),
        pill(t('unscored.long')), b.found ? null : pill(t('run.benchMissing'))),
      h('p', { class: 'note' }, t('unscored.note')),
      h('div', { class: 'kpis' },
        kpi(t('run.answered'), `${b.answered}/${b.items}`, b.errors ? `${b.errors} ${t('errors')}` : null, true),
        f.closed_answered ? kpi(t('run.closedParsed'), share(f.parsed), `${f.closed_answered} ${t('items')}`) : null,
        f.closed_answered ? kpi(t('run.closedValid'), share(f.valid)) : null,
        lg.as_asked_checked ? kpi(t('run.asAsked'), share(lg.as_asked), `${lg.as_asked_checked} ${t('items')}`) : null,
        kpi(t('h.cut'), f.cut_by_max_tokens ?? '–'),
        kpi(t('h.p50'), isNum(l.p50_s) ? l.p50_s.toFixed(2) + ' s' : '–', isNum(l.p95_s) ? `p95 ${l.p95_s.toFixed(2)} s` : null)),
      h('div', { class: 'panels' }, languagePanel(b), healthPanel(b), taskPanel(b)),
      h('div', { class: 'panels two' }, slicePanel(b)),
      readerLine(tally));
  }
  function benchSection(b, review) {
    const p = b.primary || {};
    const dia = b.diacritic_only_errors || {};
    const tally = review && review.by_benchmark ? review.by_benchmark[b.benchmark] : null;
    if (isUnscored(b)) return unscoredSection(b, tally);
    const partial = b.unscored_items > 0;
    return h('section', { class: 'card bench', id: 'b-' + slug(b.benchmark) },
      h('div', { class: 'bench-head' }, h('h2', null, b.title), h('span', { class: 'mono muted' }, `${b.benchmark} · ${b.split} · ${p.metric}`),
        b.found ? null : pill(t('run.benchMissing'))),
      partial ? h('p', { class: 'note' }, t('unscored.partial', { scored: b.scored_items, items: b.items, unscored: b.unscored_items })) : null,
      h('div', { class: 'kpis' },
        kpi(t('fair'), pct(p.fair), `95%: ${pct(p.fair_low)}–${pct(p.fair_high)}`, true),
        kpi(t('official'), pct(p.official), `95%: ${pct(p.official_low)}–${pct(p.official_high)}`),
        kpi(t('run.answered'), `${b.answered}/${b.items}`, b.left_out ? t('run.leftOut', { n: b.left_out }) : b.errors ? `${b.errors} ${t('errors')}` : null),
        partial ? kpi(t('unscored.items'), b.unscored_items, t('unscored.sub')) : null,
        b.bleu ? kpi('BLEU', `${pct(b.bleu[p.fair_level] ?? b.bleu.basic)}`, `${t('official')} ${pct(b.bleu.basic)}`) : null,
        dia.of_wrong ? kpi(t('run.diacriticsOnly'), dia.count, t('run.ofWrong', { n: dia.of_wrong })) : null),
      // Choice and yes/no sets have no ladder and no language check: their three tables fill one row.
      Object.keys(b.ladders || {}).length || (b.language || {}).checked
        ? [h('div', { class: 'panels' }, ladderPanel(b), languagePanel(b), healthPanel(b)), h('div', { class: 'panels two' }, taskPanel(b), slicePanel(b))]
        : [h('p', { class: 'muted small' }, t('run.noLadder'), ' ', t('run.noLanguage')), h('div', { class: 'panels' }, healthPanel(b), taskPanel(b), slicePanel(b))],
      tally && tally.judged ? h('div', { class: 'review-line' }, t('run.reviewTally', { reviewed: tally.reviewed, agree: tally.agree, judged: tally.judged,
        rate: isNum(tally.agreement) ? pct(tally.agreement, 0) + '%' : '–' })) : null,
      readerLine(tally));
  }
  function itemRow(it, open) {
    return h('div', { class: 'irow', role: 'button', tabindex: 0, onclick: open, onkeydown: (e) => { if (e.key === 'Enter') open(); } },
      h('div', { class: 'thumb' }, thumbEl(it)),
      h('div', { class: 'q' }, h('div', { class: 'lbl' }, `${it.benchmark} · ${it.task}`), h('div', { class: 'clamp' }, it.question || '–')),
      h('div', { class: 'ref' }, h('div', { class: 'lbl' }, t('reference')), h('div', { class: 'clamp' }, refText(it))),
      h('div', { class: 'ans' }, h('div', { class: 'lbl' }, t('answer')), h('div', { class: 'clamp' + (it.answered ? '' : ' muted') }, answerText(it))),
      it.scored === false
        ? h('div', { class: 'sc' }, h('div', { class: 'fv no', title: t('flag.unscored') }, '–'), h('div', { class: 'ov' }, t('unscored')))
        : h('div', { class: 'sc' }, h('div', { class: 'fv ' + (it.fair >= 0.5 ? 'ok' : 'no'), title: t('fair') }, pct(it.fair, 0)),
          h('div', { class: 'ov', title: t('official') }, `${t('off')} ${pct(it.official, 0)}`)),
      h('div', { class: 'flags' }, flagChips(it)));
  }
  function itemBrowser(run, ctx) {
    const name = run.name;
    const q = ctx.query;
    const benches = run.benchmarks.map((b) => b.benchmark);
    const sizes = [10, 25, 50, 100];
    const st = {
      bench: benches.includes(q.get('bench')) ? q.get('bench') : '',
      status: STATUSES.includes(q.get('status')) ? q.get('status') : 'all',
      q: q.get('q') || '',
      page: Math.max(1, parseInt(q.get('page'), 10) || 1),
      size: sizes.includes(Number(store.get('size', 25))) ? Number(store.get('size', 25)) : 25,
    };
    const benchSel = h('select', { 'aria-label': t('benchmark') }, h('option', { value: '' }, t('allBenchmarks')),
      benches.map((b) => h('option', { value: b, selected: b === st.bench }, b)));
    const statusSel = h('select', { 'aria-label': t('status') });
    const search = h('input', { type: 'search', placeholder: t('items.search'), 'aria-label': t('items.search'), value: st.q });
    const sizeSel = h('select', { 'aria-label': t('items.perPage') }, sizes.map((n) => h('option', { value: n, selected: n === st.size }, t('items.nPerPage', { n }))));
    const total = h('span', { class: 'muted small' });
    const list = h('div', { class: 'items' }, h('div', { class: 'loading', style: { padding: '16px' } }, t('loading')));
    const pager = h('div', { class: 'pager' });
    const section = h('section', { class: 'card', id: 'answers' },
      h('div', { class: 'section-head' }, h('h2', null, t('items.title')), total),
      h('div', { class: 'toolbar' }, benchSel, statusSel, search, sizeSel), list, pager);
    const fillStatus = (counts) => statusSel.replaceChildren(...STATUSES.map((x) =>
      h('option', { value: x, selected: x === st.status }, t('status.' + x) + (counts ? ` (${counts[x]})` : ''))));
    fillStatus(null);
    let reqId = 0;
    async function load(scroll) {
      const id = ++reqId;
      const params = new URLSearchParams({ page: st.page, size: st.size });
      const keep = new URLSearchParams();
      if (st.bench) { params.set('bench', st.bench); keep.set('bench', st.bench); }
      if (st.status !== 'all') { params.set('status', st.status); keep.set('status', st.status); }
      if (st.q) { params.set('q', st.q); keep.set('q', st.q); }
      if (st.page > 1) keep.set('page', st.page);
      history.replaceState(null, '', `#/run/${enc(name)}${keep.toString() ? '?' + keep : ''}`);
      list.classList.add('dim');
      let data;
      try { data = await api(`/api/runs/${enc(name)}/items?${params}`); } catch (e) { if (id === reqId) { list.classList.remove('dim'); list.replaceChildren(errorBox(e)); } return; }
      if (id !== reqId) return;
      list.classList.remove('dim');
      st.page = data.page;
      fillStatus(data.counts);
      total.textContent = t('items.total', { n: data.total });
      const items = data.items;
      list.replaceChildren(...(items.length ? items.map((it, i) => itemRow(it, () => openItem(name, items, i))) : [empty(t('items.none'))]));
      pager.replaceChildren(
        h('button', { class: 'btn', type: 'button', disabled: data.page <= 1, onclick: () => { st.page -= 1; load(true); } }, '‹ ' + t('prev')),
        h('span', { class: 'muted small' }, t('page', { page: data.page, pages: data.pages })),
        h('button', { class: 'btn', type: 'button', disabled: data.page >= data.pages, onclick: () => { st.page += 1; load(true); } }, t('next') + ' ›'));
      if (scroll) section.scrollIntoView({ block: 'start', behavior: 'smooth' });
    }
    benchSel.addEventListener('change', () => { st.bench = benchSel.value; st.page = 1; load(); });
    statusSel.addEventListener('change', () => { st.status = statusSel.value; st.page = 1; load(); });
    sizeSel.addEventListener('change', () => { st.size = Number(sizeSel.value); store.set('size', st.size); st.page = 1; load(); });
    let timer = null;
    search.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => { st.q = search.value.trim(); st.page = 1; load(); }, 250); });
    onLeave(() => clearTimeout(timer));
    load();
    return section;
  }

  async function pageRun(view, ctx, name) {
    const [run, lb] = await Promise.all([api(`/api/runs/${enc(name)}`), api('/api/leaderboard')]);
    if (!ctx.alive()) return;
    const m = run.meta;
    const others = lb.runs.filter((r) => r.name !== name && Object.keys(r.benchmarks).length);
    const earlier = others.filter((r) => runTime(r) && runTime(r) < (m.finished || m.started || '')).sort((a, b) => runTime(b).localeCompare(runTime(a)));
    const actions = [];
    if (run.scored) {
      const cmp = h('select', { 'aria-label': t('run.compareWith') }, h('option', { value: '' }, t('run.compareWith')), others.map((r) => h('option', { value: r.name }, r.name)));
      cmp.addEventListener('change', () => { if (cmp.value) location.hash = `#/compare/${enc(cmp.value)}/${enc(name)}`; });
      actions.push(others.length ? cmp : null,
        h('a', { class: 'btn', href: earlier.length ? `#/card/${enc(earlier[0].name)}/${enc(name)}` : `#/card/${enc(name)}` }, t('nav.card')),
        h('a', { class: 'btn primary', href: `#/review/${enc(name)}` }, t('run.review')));
    }
    const head = pageHead(h('span', null, name, ' ', statusPill(run.status)), null, ...actions);
    const metaLine = h('div', { class: 'meta-line' },
      h('span', null, h('b', null, m.model || '–')), h('span', null, `${t('lang')} ${m.lang || '–'}`),
      h('span', null, `${t('new.so')}: ${m.so_style || '–'}`), h('span', null, `${t('new.thinking')}: ${m.thinking === true ? t('new.on') : m.thinking === false ? t('new.off') : t('run.thinkingDefault')}`),
      h('span', null, `${when(m.started)} → ${when(m.finished)}`), h('span', { class: 'mono' }, m.endpoint || ''));
    head.querySelector('.ph-text').append(metaLine);
    view.append(head);
    const reload = () => { if (ctx.alive()) route(false); };
    if (run.job) view.append(jobBox(run.job, reload));
    const scoreBtn = () => {
      const btn = h('button', { class: 'btn primary', type: 'button' }, t('run.score'));
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try { const { job } = await api(`/api/runs/${enc(name)}/score`, {}); btn.replaceWith(jobBox(job, reload)); } catch (e) { btn.disabled = false; btn.after(errorBox(e)); }
      });
      return btn;
    };
    // Why items have no answer, with what to do about each: [kind, count] pairs, largest first.
    const gapBanner = (failed, items, parts) => h('div', { class: 'error', role: 'alert' }, h('b', null, t('st.incomplete')), ' · ',
      t('run.incompleteHead', { failed, items }),
      h('ul', { class: 'why' }, parts.map(([k, n]) => h('li', null, h('b', null, t('gap.' + k, { n })), ': ', t('fix.' + k)))));
    if (!run.scored) {
      // Unscored (an import from Gym is, until scored): run.json's counts, its missing items named by the run's source.
      const c = m.counts;
      if (m.status === 'incomplete' && c) view.append(gapBanner(c.errors + c.missing, c.items, gapParts(c, m.source)));
      view.append(h('div', { class: 'banner' }, t('run.notScored'), run.job ? null : scoreBtn()));
      if (run.planned.length) {
        view.append(h('div', { class: 'scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, h('th', null, t('benchmark')), h('th', null, t('bm.split')), h('th', { class: 'num' }, t('run.planned')))),
          h('tbody', null, run.planned.map((b) => h('tr', null, h('td', null, b.name), h('td', null, b.split || '–'), h('td', { class: 'num' }, b.items ?? '–')))))));
      }
      return;
    }
    if (run.status === 'stale' && !run.job) view.append(h('div', { class: 'banner' }, t('run.stale'), scoreBtn()));
    const gaps = run.benchmarks.reduce((acc, b) => ({ items: acc.items + (b.items || 0), errors: acc.errors + (b.errors || 0), missing: acc.missing + (b.missing || 0) }), { items: 0, errors: 0, missing: 0 });
    if (gaps.errors + gaps.missing > 0) {
      // Why, with what to do about each: the kinds of every benchmark of the run, added up.
      const why = new Map();
      for (const b of run.benchmarks) for (const [k, n] of gapParts(b, m.source)) why.set(k, (why.get(k) || 0) + n);
      view.append(gapBanner(gaps.errors + gaps.missing, gaps.items, [...why.entries()].sort((a, b) => b[1] - a[1])));
    }
    run.benchmarks.forEach((b) => view.append(benchSection(b, run.review)));
    view.append(itemBrowser(run, ctx));
  }

  // --- compare --------------------------------------------------------------------------------------
  function forest(r, span) {
    const W = 150, H = 20, mid = W / 2, k = (W / 2 - 8) / span;
    const xx = (v) => mid + Math.max(-span, Math.min(span, v)) * k;
    return s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: 'forest', role: 'img',
      'aria-label': `${t('cmp.plot')}: ${signed(r.diff)} [${signed(r.low)}, ${signed(r.high)}]` },
      s('line', { x1: mid, x2: mid, y1: 1, y2: H - 1, class: 'zero' }),
      s('line', { x1: xx(r.low), x2: xx(r.high), y1: H / 2, y2: H / 2, class: 'ci ' + r.verdict }),
      s('circle', { cx: xx(r.diff), cy: H / 2, r: 4, class: 'pt ' + r.verdict }));
  }
  function flipCard(f, onOpen) {
    return h('div', { class: 'flip', role: 'button', tabindex: 0, onclick: onOpen, onkeydown: (e) => { if (e.key === 'Enter') onOpen(); } },
      h('div', { class: 'thumb' }, thumbEl(f)),
      h('div', { class: 'flip-body' },
        h('div', { class: 'clamp2 q' }, f.question || '–'),
        h('div', { class: 'line clamp2' }, h('span', { class: 'lbl inline' }, t('reference')), refText(f)),
        h('div', { class: 'line clamp2' }, h('span', { class: 'tag' }, 'A'), ' ', h('span', { class: 'muted' }, `${pct(f.a_fair, 0)} · `), answerText(f, 'a')),
        h('div', { class: 'line clamp2' }, h('span', { class: 'tag b' }, 'B'), ' ', h('span', { class: 'muted' }, `${pct(f.b_fair, 0)} · `), answerText(f, 'b'))));
  }
  async function pageCompare(view, ctx, a, b) {
    const lb = await api('/api/leaderboard');
    if (!ctx.alive()) return;
    const scored = lb.runs.filter((r) => Object.keys(r.benchmarks).length);
    if (scored.length < 2) { view.append(pageHead(t('cmp.title')), empty(t('cmp.needTwo'))); return; }
    if (!a || !b) {
      const byTime = scored.slice().sort((x, y) => runTime(x).localeCompare(runTime(y)));
      a = byTime[byTime.length - 2].name;
      b = byTime[byTime.length - 1].name;
      history.replaceState(null, '', `#/compare/${enc(a)}/${enc(b)}`);
    }
    const data = await api(`/api/compare?a=${enc(a)}&b=${enc(b)}`);
    if (!ctx.alive()) return;
    const pick = (value, which) => {
      const sel = h('select', { 'aria-label': which }, scored.map((r) => h('option', { value: r.name, selected: r.name === value }, r.name)));
      sel.addEventListener('change', () => { location.hash = which === 'A' ? `#/compare/${enc(sel.value)}/${enc(b)}` : `#/compare/${enc(a)}/${enc(sel.value)}`; });
      return sel;
    };
    view.append(pageHead(t('cmp.title'), t('cmp.sub'), h('a', { class: 'btn', href: `#/card/${enc(a)}/${enc(b)}` }, t('nav.card'))),
      h('div', { class: 'picker' }, h('span', { class: 'tag' }, 'A'), pick(a, 'A'),
        h('a', { class: 'btn icon', href: `#/compare/${enc(b)}/${enc(a)}`, title: t('cmp.swap'), 'aria-label': t('cmp.swap') }, '⇄'),
        h('span', { class: 'tag b' }, 'B'), pick(b, 'B')),
      h('div', { class: 'meta-line', style: { marginBottom: '12px' } },
        h('span', null, h('span', { class: 'tag' }, 'A'), ` ${data.a.model || '–'} · ${when(data.a.finished)}`),
        h('span', null, h('span', { class: 'tag b' }, 'B'), ` ${data.b.model || '–'} · ${when(data.b.finished)}`)));
    if (data.settings && data.settings.length) {
      view.append(h('div', { class: 'banner' }, h('div', null, t('cmp.settings')), h('ul', null, data.settings.map((s) => h('li', null, s)))));
    }
    const unscored = data.unscored || [];
    if (unscored.length) {
      const arrow = (a, b, fmt) => `${fmt(a)} → ${fmt(b)}`;
      const sh = (x) => (isNum(x) ? pct(x) + '%' : '–');
      const sec = (x) => (isNum(x) ? x.toFixed(2) + ' s' : '–');
      const n = (m) => (m ? `${m.answered ?? '–'}/${m.items ?? '–'}` : '–');
      view.append(h('div', { class: 'section-head' }, h('h2', null, t('cmp.unscored')), h('span', { class: 'muted small' }, t('cmp.unscoredNote'))),
        h('div', { class: 'scroll', style: { marginBottom: '20px' } }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, h('th', null, t('benchmark')), h('th', { class: 'num' }, t('run.answered')), h('th', { class: 'num' }, t('run.closedParsed')),
            h('th', { class: 'num' }, t('run.closedValid')), h('th', { class: 'num' }, t('run.asAsked')), h('th', { class: 'num' }, t('h.p50')))),
          h('tbody', null, unscored.map((u) => h('tr', null, h('td', null, h('div', null, u.title), h('div', { class: 'mono muted' }, u.benchmark)),
            h('td', { class: 'num nowrap' }, `${n(u.a)} → ${n(u.b)}`),
            h('td', { class: 'num nowrap' }, arrow((u.a || {}).parsed, (u.b || {}).parsed, sh)),
            h('td', { class: 'num nowrap' }, arrow((u.a || {}).valid, (u.b || {}).valid, sh)),
            h('td', { class: 'num nowrap' }, arrow((u.a || {}).as_asked, (u.b || {}).as_asked, sh)),
            h('td', { class: 'num nowrap' }, arrow((u.a || {}).p50_s, (u.b || {}).p50_s, sec))))))));
    }
    if (!data.rows.length) { if (!unscored.length) view.append(empty(t('cmp.noCommon'))); return; }
    const span = Math.max(0.02, ...data.rows.map((r) => Math.max(Math.abs(r.low || 0), Math.abs(r.high || 0), Math.abs(r.diff || 0))));
    view.append(h('div', { class: 'scroll', style: { marginBottom: '20px' } }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, h('th', null, t('benchmark')), h('th', { class: 'num' }, t('cmp.items')), h('th', { class: 'num' }, 'A'), h('th', { class: 'num' }, 'B'),
        h('th', { class: 'num' }, t('cmp.change')), h('th', { 'aria-label': t('cmp.plot') }, ''), h('th', { class: 'num' }, t('cmp.interval')), h('th', { class: 'num' }, 'p'),
        h('th', null, t('cmp.verdict')), h('th', { class: 'num' }, t('cmp.detectable')))),
      h('tbody', null, data.rows.map((r) => h('tr', null,
        h('td', null, h('div', null, r.title), h('div', { class: 'mono muted' }, r.benchmark)),
        h('td', { class: 'num' }, r.items, r.dropped ? h('div', { class: 'small nowrap' }, t('cmp.dropped', { n: r.dropped })) : null,
          r.a_items !== r.items || r.b_items !== r.items ? h('div', { class: 'small muted nowrap' }, t('cmp.subset', { a: r.a_items, b: r.b_items })) : null),
        h('td', { class: 'num' }, pct(r.a_mean)), h('td', { class: 'num' }, pct(r.b_mean)),
        h('td', { class: 'num' }, h('b', null, signed(r.diff))),
        h('td', null, forest(r, span)),
        h('td', { class: 'num nowrap' }, `[${signed(r.low)}, ${signed(r.high)}]`),
        h('td', { class: 'num' }, isNum(r.p) ? r.p.toFixed(3) : '–'),
        h('td', null, verdictPill(r.verdict)),
        h('td', { class: 'num' }, pct(r.detectable))))))));
    view.append(h('div', { class: 'section-head' }, h('h2', null, t('cmp.flips')), h('span', { class: 'muted small' }, t('cmp.flipsNote', { right: data.right_at }))));
    data.flips.forEach((f, n) => {
      const a2b = f.a_right_b_wrong.map((x) => Object.assign({ benchmark: f.benchmark }, x));
      const b2a = f.b_right_a_wrong.map((x) => Object.assign({ benchmark: f.benchmark }, x));
      const col = (title, list, totalN, wrongRun) => h('div', { class: 'flipcol' },
        h('h3', null, title, h('span', { class: 'muted small' }, totalN > list.length ? t('cmp.shown', { shown: list.length, total: totalN }) : String(totalN))),
        list.length ? list.map((x, i) => flipCard(x, () => openItem(wrongRun, list, i))) : h('p', { class: 'muted small' }, t('cmp.noFlips')));
      view.append(h('details', { class: 'flipset', open: n === 0 },
        h('summary', null, h('b', null, f.title), h('span', { class: 'muted small' }, `${t('cmp.a2b')}: ${f.a_right_b_wrong_total} · ${t('cmp.b2a')}: ${f.b_right_a_wrong_total}`)),
        h('div', { class: 'flipcols' }, col(t('cmp.a2b'), a2b, f.a_right_b_wrong_total, b), col(t('cmp.b2a'), b2a, f.b_right_a_wrong_total, a))));
    });
  }

  // --- benchmarks ------------------------------------------------------------------------------------
  function censusView(c) {
    const cl = c.ceiling_loss || {};
    const tone = c.tone || {}, iy = c.iy || {};
    const share = (x) => (isNum(x) ? pct(x) + '%' : '–');
    const line = (label, words, using, lost, frac) => h('tr', null, h('td', null, label), h('td', { class: 'num' }, words ?? '–'),
      h('td', { class: 'num' }, using ?? '–'), h('td', { class: 'num' }, lost ?? '–'), h('td', { class: 'num' }, share(frac)));
    const words = [...(tone.top_words || []), ...(iy.top_words || [])];
    const clashes = (c.examples && c.examples.clash) || [];
    return h('div', null,
      h('dl', { class: 'kv compact' }, kv(t('cen.textItems'), c.text_items), kv(t('cen.answers'), c.answers), kv(t('cen.nonNfc'), c.non_nfc_items),
        kv(t('cen.clash'), c.question_answer_clash), kv(t('cen.invalid'), share(c.invalid_syllable_share))),
      h('div', { class: 'scroll' }, h('table', { class: 'data compact' },
        h('thead', null, h('tr', null, [t('cen.kind'), t('cen.words'), t('cen.using'), t('cen.lost'), t('cen.share')].map((x, i) => h('th', { class: i ? 'num' : null }, x)))),
        h('tbody', null,
          line(t('cen.tone'), tone.words_with_both_spellings, tone.items_using_such_a_word, tone.items_lost, cl.tone),
          line(t('cen.iy'), iy.words_with_both_spellings, iy.items_using_such_a_word, iy.items_lost, cl.iy),
          line(t('cen.nfc'), null, c.non_nfc_items, c.non_nfc_items, cl.nfc),
          line(t('cen.any'), null, null, null, cl.any_spelling)))),
      h('h3', null, t('cen.top')),
      words.length ? h('div', null, words.map((w) => chip(Object.entries(w).map(([k, v]) => `${k} ${v}`).join(' · ')))) : h('p', { class: 'muted small' }, t('cen.none')),
      clashes.length ? [h('h3', null, t('cen.clashes')), h('div', null, clashes.map((x) => chip(`${x.question_word} / ${x.answer_word}`)))] : null);
  }
  function benchCard(b) {
    const box = h('div', { class: 'census' });
    const splitSel = b.splits.length > 1 ? h('select', { class: 'small', 'aria-label': t('bm.split') },
      b.splits.map((x) => h('option', { value: x.name, selected: x.name === b.default_split }, x.name))) : null;
    const btn = h('button', { class: 'btn', type: 'button' }, t('bm.censusRun'));
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      box.replaceChildren(h('p', { class: 'muted small' }, t('loading')));
      try {
        const r = await api(`/api/benchmarks/${enc(b.key)}/census${splitSel ? '?split=' + enc(splitSel.value) : ''}`);
        box.replaceChildren(censusView(r.census));
      } catch (e) { box.replaceChildren(errorBox(e)); }
      btn.disabled = false;
    });
    const used = b.used_by.length ? h('span', null, b.used_by.map((r) => h('a', { class: 'runlink', href: `#/run/${enc(r)}` }, r))) : '–';
    const pw = b.power;
    return h('section', { class: 'card bcard' },
      h('div', { class: 'bcard-head' }, h('div', null, h('h2', null, b.title), h('div', { class: 'mono muted' }, b.name)),
        h('div', { class: 'pills' }, b.lang ? pill(b.lang) : null, b.text_only ? pill(t('bm.textOnly')) : null, b.listed ? null : pill(t('bm.notListed')))),
      h('dl', { class: 'kv' },
        kv(t('bm.source'), linkify(b.source)), kv(t('bm.licence'), b.licence),
        kv(t('bm.metrics'), h('span', null, b.metrics.map((x) => chip(x, x === b.primary ? 'hot' : null)))),
        kv(t('bm.official'), b.official),
        b.notes ? kv(t('bm.notes'), b.notes) : null,
        kv(t('bm.splits'), b.splits.map((x) => `${x.name}: ${x.items ?? '?'}`).join(' · ')),
        pw ? kv(t('bm.power1'), `±${pct(pw.half_width)} · ${t('bm.det10')} ${pct(pw.detectable_10)} · ${t('bm.det25')} ${pct(pw.detectable_25)}`) : null,
        kv(t('bm.usedBy'), used),
        kv(t('bm.path'), h('span', { class: 'mono' }, b.path))),
      h('div', { class: 'toolbar' }, btn, splitSel, h('span', { class: 'muted small' }, t('bm.censusNote'))),
      box);
  }
  async function pageBenchmarks(view, ctx) {
    let ns = String(store.get('powerN', '100,400')).split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0);
    const powerUrl = () => '/api/power' + (ns.length ? '?' + ns.map((n) => 'n=' + n).join('&') : '');
    const [data, power] = await Promise.all([api('/api/benchmarks'), api(powerUrl())]);
    if (!ctx.alive()) return;
    view.append(pageHead(t('bm.title'), t('bm.sub')));
    const powerBox = h('div');
    const paint = (rows) => powerBox.replaceChildren(h('div', { class: 'scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, h('th', null, t('bm.set')), h('th', null, t('bm.split')), h('th', { class: 'num' }, t('col.items')),
        h('th', { class: 'num' }, t('bm.oneRun')), h('th', { class: 'num' }, t('bm.det10')), h('th', { class: 'num' }, t('bm.det25')))),
      h('tbody', null, rows.map((r) => h('tr', null, h('td', null, r.custom ? h('i', null, r.name) : r.title, r.custom ? null : h('div', { class: 'mono muted' }, r.name)),
        h('td', null, r.split || '–'), h('td', { class: 'num' }, r.items), h('td', { class: 'num' }, '±' + pct(r.half_width)),
        h('td', { class: 'num' }, pct(r.detectable_10)), h('td', { class: 'num' }, pct(r.detectable_25))))))));
    paint(power.rows);
    const nInput = h('input', { type: 'text', value: ns.join(', '), 'aria-label': t('bm.powerN'), inputmode: 'numeric', style: { width: '160px' } });
    const apply = h('button', { class: 'btn', type: 'button' }, t('bm.powerApply'));
    const update = async () => {
      ns = nInput.value.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0 && n <= 1e7).slice(0, 12);
      store.set('powerN', ns.join(','));
      try { paint((await api(powerUrl())).rows); } catch (e) { powerBox.replaceChildren(errorBox(e)); }
    };
    apply.addEventListener('click', update);
    nInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') update(); });
    view.append(h('section', { class: 'card' }, h('div', { class: 'section-head' }, h('h2', null, t('bm.power'))),
      h('p', { class: 'muted small' }, t('bm.powerNote')),
      h('div', { class: 'toolbar' }, h('label', { class: 'small muted' }, t('bm.powerN')), nInput, apply), powerBox));
    if (!data.benchmarks.length) { view.append(empty(t('bm.empty'))); return; }
    view.append(h('div', { class: 'bench-grid' }, data.benchmarks.map(benchCard)));
  }

  // --- a new run ----------------------------------------------------------------------------------------
  async function pageNew(view, ctx) {
    const [bm, jobs, eps] = await Promise.all([api('/api/benchmarks'), api('/api/jobs'), api('/api/endpoints')]);
    if (!ctx.alive()) return;
    view.append(pageHead(t('new.title'), t('new.sub')));
    const server = h('input', { type: 'text', id: 'f-server', value: store.get('server', 'http://localhost:8000/v1'), spellcheck: 'false', autocomplete: 'off' });
    // A registered endpoint by name (its key stays on the server), or an address on this machine.
    const registered = eps.endpoints || [];
    const epSel = registered.length ? h('select', { id: 'f-endpoint' },
      registered.map((e) => h('option', { value: e.name }, `${e.name} · ${e.url}` + (e.key ? ` (${t('new.keyed')})` : ''))),
      h('option', { value: '' }, t('new.local'))) : null;
    if (epSel) {
      const last = store.get('endpoint', registered[0].name);
      epSel.value = last === '' || registered.some((e) => e.name === last) ? last : registered[0].name;
    }
    const target = () => (epSel && epSel.value ? { endpoint: epSel.value } : { server: server.value.trim() });
    const serverRow = h('div', { class: 'inline' }, server);
    const showServer = () => { serverRow.hidden = !!(epSel && epSel.value); };
    showServer();
    const modelSel = h('select', { id: 'f-model' }, h('option', { value: '' }, t('new.firstModel')));
    const modelMsg = h('span', { class: 'muted small' });
    const loadBtn = h('button', { class: 'btn', type: 'button' }, t('new.loadModels'));
    const doctorBtn = h('button', { class: 'btn', type: 'button' }, t('new.doctor'));
    const so = h('select', { id: 'f-so' }, ['structured', 'guided', 'trtedge', 'none'].map((v) => h('option', { value: v }, v)));
    const thinking = h('select', { id: 'f-thinking' }, [['default', t('new.default')], ['on', t('new.on')], ['off', t('new.off')]].map(([v, l]) => h('option', { value: v }, l)));
    const langs = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': t('new.lang') },
      ['vi', 'en'].map((v) => h('label', null, h('input', { type: 'radio', name: 'f-lang', value: v, checked: v === 'vi' }), v)));
    const limit = h('input', { type: 'number', id: 'f-limit', min: 1, step: 1, placeholder: t('all'), inputmode: 'numeric' });
    const nameIn = h('input', { type: 'text', id: 'f-name', spellcheck: 'false', autocomplete: 'off' });
    let nameTouched = false;
    nameIn.addEventListener('input', () => { nameTouched = true; });
    const checks = h('div', { class: 'checks' }, bm.benchmarks.length ? bm.benchmarks.map((b) => {
      const size = (b.splits.find((x) => x.name === b.default_split) || {}).items;
      return h('label', { class: 'check' + (b.text_only ? ' off' : '') }, h('input', { type: 'checkbox', value: b.key, disabled: b.text_only }),
        h('span', null, h('b', null, b.title), h('small', { class: 'muted' }, `${b.name} · ${b.default_split || '–'} · ${size ?? '?'} ${t('items')}` + (b.text_only ? ` · ${t('bm.textOnly')}` : ''))));
    }) : empty(t('new.noBench')));
    const workers = h('input', { type: 'number', id: 'f-workers', min: 1, max: 64, value: 8 });
    const timeout = h('input', { type: 'number', id: 'f-timeout', min: 5, max: 3600, value: 180 });
    const seed = h('input', { type: 'number', id: 'f-seed', min: 0, value: 2026 });
    const start = h('button', { class: 'btn primary', type: 'submit' }, t('new.start'));
    const formMsg = h('div', { class: 'form-msg', role: 'status' });
    const doctorOut = h('div');
    const jobsBox = h('div', { class: 'jobs' });
    const suggest = () => {
      if (nameTouched) return;
      const d = new Date();
      const model = modelSel.value || (modelSel.options[1] ? modelSel.options[1].value : '');
      nameIn.value = `${slug((model.split('/').pop() || 'run'))}-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
    };
    async function loadModels() {
      const where = target();
      if (!where.endpoint && !where.server) return;
      if (where.server) store.set('server', where.server);
      store.set('endpoint', where.endpoint || '');
      modelMsg.textContent = t('loading');
      try {
        const { models } = await api('/api/models', where);
        const keep = modelSel.value;
        modelSel.replaceChildren(h('option', { value: '' }, t('new.firstModel')), ...models.map((x) => h('option', { value: x }, x)));
        modelSel.value = models.includes(keep) ? keep : models[0] || '';
        modelMsg.textContent = t(models.length === 1 ? 'new.modelLoaded1' : 'new.modelsLoaded', { n: models.length });
      } catch (e) { modelMsg.textContent = e.message; }
      suggest();
    }
    loadBtn.addEventListener('click', loadModels);
    server.addEventListener('change', loadModels);
    if (epSel) epSel.addEventListener('change', () => { showServer(); loadModels(); });
    modelSel.addEventListener('change', suggest);
    doctorBtn.addEventListener('click', async () => {
      doctorBtn.disabled = true;
      doctorOut.replaceChildren(h('p', { class: 'muted small' }, t('new.doctorRunning')));
      try {
        const { checks: res } = await api('/api/doctor', Object.assign(target(), { model: modelSel.value, thinking: thinking.value }));
        doctorOut.replaceChildren(h('p', { class: 'muted small' }, t('new.doctorNote')), h('div', { class: 'scroll' }, h('table', { class: 'data' },
          h('tbody', null, res.map((c) => h('tr', null, h('td', null, c.ok ? pill('ok', 'ok') : c.doubt ? pill('??', '') : pill('no', 'strong')), h('td', { class: 'nowrap' }, h('b', null, c.name)), h('td', null, c.detail)))))));
      } catch (e) { doctorOut.replaceChildren(errorBox(e)); }
      doctorBtn.disabled = false;
    });
    const form = h('form', { class: 'card form', novalidate: true },
      epSel ? row(t('new.endpoint'), epSel) : null,
      row(t('new.server'), h('div', { class: 'inline', id: 'f-server-row' }, serverRow, loadBtn, doctorBtn), t('new.localHint')),
      doctorOut,
      row(t('new.model'), h('div', { class: 'inline' }, modelSel, modelMsg)),
      h('div', { class: 'grid2' }, row(t('new.so'), so), row(t('new.thinking'), thinking), row(t('new.lang'), langs), row(t('new.limit'), limit, t('new.limitHint'))),
      row(t('new.benchmarks'), checks),
      row(t('new.name'), nameIn, t('new.nameHint')),
      h('details', { class: 'adv' }, h('summary', null, t('new.advanced')),
        h('div', { class: 'grid3' }, row(t('new.workers'), workers), row(t('new.timeout'), timeout), row(t('new.seed'), seed))),
      h('div', { class: 'form-actions' }, start, formMsg));
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const keys = [...checks.querySelectorAll('input[type=checkbox]:checked')].map((x) => x.value);
      if (!keys.length) { formMsg.textContent = t('new.pickBench'); return; }
      start.disabled = true;
      formMsg.textContent = '';
      const body = {
        ...target(), model: modelSel.value, so_style: so.value, thinking: thinking.value,
        lang: (form.querySelector('input[name=f-lang]:checked') || {}).value || 'vi', benchmarks: keys,
        limit: limit.value ? Number(limit.value) : null, name: nameIn.value.trim(),
        workers: Number(workers.value) || 8, timeout: Number(timeout.value) || 180, seed: seed.value === '' ? 2026 : Number(seed.value),
      };
      if (body.server) store.set('server', body.server);
      store.set('endpoint', body.endpoint || '');
      try {
        const { job } = await api('/api/runs', body);
        jobsBox.querySelector('.empty')?.remove();
        jobsBox.prepend(jobBox(job));
        nameTouched = false;
        suggest();
      } catch (err) { formMsg.textContent = err.message; }
      start.disabled = false;
    });
    suggest();
    view.append(form, h('section', null, h('div', { class: 'section-head' }, h('h2', null, t('new.jobs'))), jobsBox));
    if (jobs.jobs.length) jobs.jobs.forEach((j) => jobsBox.append(jobBox(j))); else jobsBox.append(empty(t('new.noJobs')));
    if (epSel ? epSel.value || store.get('server', '') : store.get('server', '')) loadModels();
  }

  // --- the native reviewer ------------------------------------------------------------------------------
  async function pageReview(view, ctx, name) {
    const bench = ctx.query.get('bench') || '';
    const data = await api(`/api/runs/${enc(name)}/review${bench ? '?bench=' + enc(bench) : ''}`);
    if (!ctx.alive()) return;
    let only = store.get('rv.only', '1') === '1';
    const queue = data.queue;
    let tally = data.tally;
    const benchSel = h('select', { 'aria-label': t('benchmark') }, h('option', { value: '' }, t('allBenchmarks')),
      data.benchmarks.map((b) => h('option', { value: b, selected: b === bench }, b)));
    benchSel.addEventListener('change', () => { location.hash = `#/review/${enc(name)}${benchSel.value ? '?bench=' + enc(benchSel.value) : ''}`; });
    const onlyBox = h('input', { type: 'checkbox', checked: only });
    onlyBox.addEventListener('change', () => { only = onlyBox.checked; store.set('rv.only', only ? '1' : '0'); });
    const tallyEl = h('div', { class: 'tally' });
    const stage = h('div');
    view.append(pageHead(t('rv.title', { run: name }), t('rv.sub'), h('a', { class: 'btn', href: `#/run/${enc(name)}` }, '← ' + t('rv.back'))),
      h('div', { class: 'toolbar' }, benchSel, h('label', { class: 'toggle' }, onlyBox, t('rv.unreviewed'))), tallyEl, stage);
    function paintTally() {
      const done = queue.filter((x) => x.verdict).length;
      const tl = bench ? (tally.by_benchmark || {})[bench] : tally;
      tallyEl.replaceChildren(h('div', { class: 'bar' }, h('i', { style: { width: (100 * done / Math.max(1, queue.length)).toFixed(1) + '%' } })),
        h('div', { class: 'tally-line' }, h('b', null, t('rv.progress', { done, total: queue.length })),
          tl && tl.judged ? ' · ' + t('rv.agreement', { agree: tl.agree, judged: tl.judged, rate: pct(tl.agreement, 0) + '%' }) : null,
          tl && tl.judged ? ` · ${t('rv.hraw', { n: tl.human_right_auto_wrong })} · ${t('rv.hwar', { n: tl.human_wrong_auto_right })}` : null,
          tl && tl.unscored_judged ? ' · ' + t('rv.readerRight', { right: tl.unscored_right, judged: tl.unscored_judged, rate: pct(tl.reader_right, 0) + '%' }) : null,
          tl && tl.reviewed ? ` · ${t('rv.unclear', { n: tl.kho_hieu })}` : null));
    }
    paintTally();
    if (data.unreadable) stage.append(errorBox(new Error(t('rv.unreadable'))));
    if (!queue.length) { stage.append(empty(t('rv.empty'))); return; }
    const cache = new Map();
    const detail = (x) => {
      const key = x.benchmark + '\u0000' + x.id;
      if (!cache.has(key)) {
        cache.set(key, api(`/api/runs/${enc(name)}/item?bench=${enc(x.benchmark)}&id=${enc(x.id)}`).catch((e) => { cache.delete(key); throw e; }));
      }
      return cache.get(key);
    };
    let i = parseInt(ctx.query.get('i'), 10) - 1;
    if (!(i >= 0 && i < queue.length)) {
      const first = only ? queue.findIndex((x) => !x.verdict) : 0;
      i = first >= 0 ? first : 0;
    }
    let seq = 0;
    let note = null;
    async function show(j) {
      i = Math.max(0, Math.min(queue.length - 1, j));
      const x = queue[i];
      const keep = new URLSearchParams();
      if (bench) keep.set('bench', bench);
      keep.set('i', i + 1);
      history.replaceState(null, '', `#/review/${enc(name)}?${keep}`);
      const my = ++seq;
      stage.classList.add('dim');
      let d;
      try { d = await detail(x); } catch (e) { if (my === seq) { stage.classList.remove('dim'); stage.replaceChildren(errorBox(e)); } return; }
      if (my !== seq) return;
      stage.classList.remove('dim');
      stage.replaceChildren(card(x, d));
      if (queue[i + 1]) detail(queue[i + 1]).catch(() => {});
    }
    function card(x, d) {
      note = h('textarea', { rows: 2, placeholder: t('rv.note'), 'aria-label': t('rv.note') });
      note.value = x.note || '';
      note.addEventListener('keydown', (e) => { if (e.key === 'Escape') note.blur(); });
      const btn = (code, label, key, hint) => {
        const b = h('button', { class: 'btn verdict' + (x.verdict === code ? ' on' : ''), type: 'button', 'aria-pressed': x.verdict === code ? 'true' : 'false' },
          h('span', null, label), LANG === 'en' ? h('small', null, hint) : null, h('kbd', null, key));
        b.addEventListener('click', () => decide(code));
        return b;
      };
      const clear = x.verdict ? h('button', { class: 'btn ghost', type: 'button' }, t('rv.clear')) : null;
      if (clear) clear.addEventListener('click', () => decide(null));
      return h('div', { class: 'card review-card' },
        h('div', null, mediaBlock(d)),
        h('div', { class: 'rc-body' },
          h('div', { class: 'rc-meta' }, h('span', { class: 'mono muted' }, `${x.benchmark} · ${x.id}`), h('span', { class: 'muted small' }, t('rv.position', { i: i + 1, n: queue.length }))),
          h('div', null, chip(`${t('rv.why')}: ${whyText(d)}`, 'hot')),
          field(t('question'), d.question || '–', 'big'),
          choicesList(d),
          field(t('reference'), refsBlock(d)),
          field(t('answer'), h('div', { class: 'answer-text' + (d.answered ? '' : ' muted') }, answerText(d))),
          h('div', { class: 'rc-auto' }, h('span', { class: 'lbl inline' }, t('rv.auto')),
            d.scored === false ? `${t('unscored.long')} ` : `${t('fair')} ${pct(d.fair, 0)} · ${t('official')} ${pct(d.official, 0)} `, flagChips(d)),
          h('div', { class: 'verdicts' }, btn('dung', 'Đúng', '1', t('rv.right')), btn('sai', 'Sai', '2', t('rv.wrong')), btn('kho_hieu', 'Khó hiểu', '3', t('rv.unclearHint')), clear),
          note,
          h('div', { class: 'rc-nav' },
            h('button', { class: 'btn', type: 'button', disabled: i <= 0, onclick: () => show(i - 1) }, '← ' + t('prev')),
            h('button', { class: 'btn', type: 'button', disabled: i >= queue.length - 1, onclick: () => show(i + 1) }, t('next') + ' →'))));
    }
    let busy = false;
    async function decide(code) {
      const x = queue[i];
      if (!x || busy) return;
      busy = true;
      try {
        const res = await api(`/api/runs/${enc(name)}/review`, { benchmark: x.benchmark, id: x.id, verdict: code, note: note ? note.value : '' });
        x.verdict = res.saved ? res.saved.verdict : null;
        x.note = res.saved ? res.saved.note : '';
        tally = res.tally;
        paintTally();
        if (code) {
          let j = i + 1;
          if (only) while (j < queue.length && queue[j].verdict) j += 1;
          if (j < queue.length) { busy = false; return show(j); }
          if (only && queue.every((q) => q.verdict)) { stage.replaceChildren(empty(t('rv.done'))); busy = false; return; }
        }
        await show(i);
      } catch (e) {
        stage.prepend(errorBox(e));
      }
      busy = false;
    }
    const onKey = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || !$modal.hidden || (e.target.closest && e.target.closest('input, textarea, select'))) return;
      const map = { 1: 'dung', 2: 'sai', 3: 'kho_hieu' };
      const clip = stage.querySelector('video');
      if (map[e.key]) { e.preventDefault(); decide(map[e.key]); } else if (e.key === 'ArrowLeft') { e.preventDefault(); show(i - 1); } else if (e.key === 'ArrowRight') { e.preventDefault(); show(i + 1); }
      else if (e.key === 'k' && clip) { e.preventDefault(); if (clip.paused) clip.play().catch(() => {}); else clip.pause(); }
    };
    document.addEventListener('keydown', onKey);
    onLeave(() => document.removeEventListener('keydown', onKey));
    show(i);
  }

  // --- the progress card ------------------------------------------------------------------------------
  function inline(text) {
    const out = [];
    const re = /\*\*(.+?)\*\*/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) out.push(text.slice(last, m.index));
      out.push(h('strong', null, m[1]));
      last = re.lastIndex;
    }
    if (last < text.length) out.push(text.slice(last));
    return out;
  }
  function markdown(md) {
    const root = h('div', { class: 'md-body' });
    const lines = md.split('\n');
    const cells = (l) => l.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map((c) => c.trim());
    for (let k = 0; k < lines.length;) {
      if (lines[k].startsWith('|')) {
        const block = [];
        while (k < lines.length && lines[k].startsWith('|')) block.push(lines[k++]);
        root.append(h('div', { class: 'scroll' }, h('table', { class: 'data compact' },
          h('thead', null, h('tr', null, cells(block[0]).map((c) => h('th', null, inline(c))))),
          h('tbody', null, block.slice(2).map((l) => h('tr', null, cells(l).map((c) => h('td', null, inline(c)))))))));
      } else if (lines[k].startsWith('- ')) {
        const ul = h('ul');
        while (k < lines.length && lines[k].startsWith('- ')) ul.append(h('li', null, inline(lines[k++].slice(2))));
        root.append(ul);
      } else {
        if (lines[k].trim()) root.append(h('p', null, inline(lines[k])));
        k += 1;
      }
    }
    return root;
  }
  async function pageCard(view, ctx, a, b) {
    const qs = a && b ? `?a=${enc(a)}&b=${enc(b)}` : a ? `?a=${enc(a)}` : '';
    let data;
    try {
      data = await api('/api/card' + qs);
    } catch (e) {
      if (e.status === 404 && !qs) { view.append(pageHead(t('card.title'), t('card.sub')), empty(t('card.none'))); return; }
      throw e;
    }
    if (!ctx.alive()) return;
    const [base, latest] = data.runs.length === 2 ? data.runs : ['', data.runs[0]];
    const choices = data.choices.slice().reverse();
    const baseSel = h('select', { 'aria-label': t('card.baseline') }, h('option', { value: '' }, t('card.alone')), choices.map((n) => h('option', { value: n, selected: n === base }, n)));
    const latestSel = h('select', { 'aria-label': t('card.latest') }, choices.map((n) => h('option', { value: n, selected: n === latest }, n)));
    const go = () => { location.hash = baseSel.value ? `#/card/${enc(baseSel.value)}/${enc(latestSel.value)}` : `#/card/${enc(latestSel.value)}`; };
    baseSel.addEventListener('change', go);
    latestSel.addEventListener('change', go);
    const area = h('textarea', { class: 'md', readonly: true, rows: Math.min(26, data.markdown.split('\n').length + 1), spellcheck: 'false', 'aria-label': 'Markdown' });
    area.value = data.markdown;
    const copy = h('button', { class: 'btn primary', type: 'button' }, t('copy'));
    copy.addEventListener('click', () => copyText(data.markdown, copy, area));
    view.append(pageHead(t('card.title'), t('card.sub'), copy),
      h('div', { class: 'toolbar' }, h('label', { class: 'small muted' }, t('card.baseline')), baseSel, h('label', { class: 'small muted' }, t('card.latest')), latestSel),
      h('div', { class: 'grid-card' }, h('section', { class: 'card' }, h('h2', null, 'Markdown'), area),
        h('section', { class: 'card' }, h('h2', null, t('card.preview')), markdown(data.markdown))));
  }

  // --- frame and routes ------------------------------------------------------------------------------
  const NAV = [['', 'nav.leaderboard'], ['benchmarks', 'nav.benchmarks'], ['new', 'nav.new'], ['card', 'nav.card']];
  function logo() {
    return s('svg', { viewBox: '0 0 32 32', 'aria-hidden': 'true' }, s('rect', { width: 32, height: 32, rx: 7, fill: '#76b900' }),
      s('path', { d: 'M8.5 9.5 16 23.5l7.5-14', fill: 'none', stroke: '#0b1400', 'stroke-width': 3.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  }
  function renderHeader() {
    document.documentElement.lang = LANG;
    $top.replaceChildren(
      h('a', { class: 'brand', href: '#/' }, logo(), 'vieval'),
      h('nav', { class: 'nav', 'aria-label': 'vieval' }, NAV.map(([p, k]) => h('a', { href: '#/' + p, 'data-page': p }, t(k)))),
      h('div', { class: 'spacer' }),
      h('div', { class: 'langs', role: 'group', 'aria-label': 'Language / Ngôn ngữ' }, ['en', 'vi'].map((l) => {
        const b = h('button', { type: 'button', class: l === LANG ? 'on' : null, 'aria-pressed': l === LANG ? 'true' : 'false', lang: l }, l.toUpperCase());
        b.addEventListener('click', () => { if (l !== LANG) { LANG = l; store.set('lang', l); renderHeader(); renderFoot(); route(false); } });
        return b;
      })));
    markNav();
  }
  function markNav() {
    const page = (location.hash.replace(/^#\/?/, '').split(/[/?]/)[0]) || '';
    const section = ['run', 'compare', 'review'].includes(page) ? '' : page;
    $top.querySelectorAll('.nav a').forEach((a) => a.classList.toggle('on', a.dataset.page === section));
  }
  let INFO = null;
  function renderFoot() {
    $foot.textContent = INFO ? t('foot', { version: INFO.version, dir: INFO.runs_dir }) : '';
  }
  let cleanups = [];
  function onLeave(fn) { cleanups.push(fn); }
  let renderId = 0;
  async function route(scrollTop) {
    const id = ++renderId;
    cleanups.splice(0).forEach((fn) => { try { fn(); } catch (e) { /* already gone */ } });
    closeModal();
    markNav();
    const raw = location.hash.replace(/^#/, '') || '/';
    const qi = raw.indexOf('?');
    const parts = (qi < 0 ? raw : raw.slice(0, qi)).split('/').filter(Boolean).map((x) => { try { return decodeURIComponent(x); } catch (e) { return x; } });
    const query = new URLSearchParams(qi < 0 ? '' : raw.slice(qi + 1));
    const ctx = { alive: () => id === renderId, query };
    const view = h('div', { class: 'view' });
    if (scrollTop !== false) $main.replaceChildren(h('div', { class: 'loading' }, t('loading')));
    try {
      const [page, x, y] = parts;
      if (!page) await pageLeaderboard(view, ctx);
      else if (page === 'run' && x) await pageRun(view, ctx, x);
      else if (page === 'compare') await pageCompare(view, ctx, x, y);
      else if (page === 'benchmarks') await pageBenchmarks(view, ctx);
      else if (page === 'new') await pageNew(view, ctx);
      else if (page === 'review' && x) await pageReview(view, ctx, x);
      else if (page === 'card') await pageCard(view, ctx, x, y);
      else view.append(empty(t('notfound')));
    } catch (e) {
      if (!ctx.alive()) return;
      view.replaceChildren(errorBox(e));
    }
    if (!ctx.alive()) return;
    $main.replaceChildren(view);
    if (scrollTop !== false) window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', () => route(true));
  renderHeader();
  route(true);
  api('/api/info').then((info) => { INFO = info; renderFoot(); }).catch(() => {});
})();
