"""DotLib AI — Streamlit interface for the existing Liberty RAG backend."""
import streamlit as st
import config
from llm_errors import LLMServiceError

st.set_page_config(page_title='DotLib AI', page_icon='📗', layout='wide', initial_sidebar_state='collapsed')
MANUAL_URL = 'https://zao111222333.github.io/liberty-db/2020.09/reference_manual.html'
EXAMPLES = [
    ('Understand an attribute', 'What is the timing_sense attribute?'),
    ('Explore cell properties', 'Compare the two area attributes in the manual'),
    ('Compare timing tables', 'Difference between cell_rise and cell_fall'),
    ('Find syntax and values', 'Which values can timing_type take?'),
]
CHIP = '''<svg width="42" height="42" viewBox="0 0 48 48" fill="none" stroke="#768363" stroke-width="2" stroke-linecap="round"><rect x="11" y="11" width="26" height="26" rx="5"/><path d="M17 5v6m7-6v6m7-6v6M17 37v6m7-6v6m7-6v6M5 17h6m-6 7h6m-6 7h6m26-14h6m-6 7h6m-6 7h6M21 18v12h9"/><circle cx="17" cy="30" r="1"/></svg>'''
CSS = '''<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Caveat:wght@500&display=swap');
:root {color-scheme:light; --cream:#F8EFE3;--paper:#FFFBF5;--ink:#211811;--muted:#796B5B;--line:#E3D6C6;--olive:#768363;}
.stApp,[data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:var(--cream);color:var(--ink);}
.stApp, .stMarkdown, .stButton button, .stLinkButton a, textarea, input, h1,h2,h3,h4 {font-family:Inter,Arial,sans-serif;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label {color:var(--ink);}
[data-testid="stSidebar"] {background:#F1E6D8;border-right:1px solid var(--line);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:var(--muted);}
[data-testid="stAppViewBlockContainer"], .block-container {max-width:1150px;padding-top:3rem;padding-bottom:3rem;}
.stButton button,.stLinkButton a {border:1px solid var(--line);border-radius:9px;background:var(--paper);color:var(--ink);transition:transform .18s,background .18s;white-space:normal;}
.stButton button:hover,.stLinkButton a:hover {background:#EFE2D0;color:var(--ink);border-color:#B8A58D;transform:translateY(-1px);}
.stButton button[kind="primary"] {background:var(--ink);color:var(--paper);border-color:var(--ink);}
.stButton button[kind="primary"] p {color:var(--paper);}
.stButton button[kind="primary"]:hover {background:#49392B;}
.stButton button:focus-visible,.stLinkButton a:focus-visible {outline:2px solid var(--olive);outline-offset:3px;}
.brand {display:flex;align-items:center;gap:10px;font-size:23px;font-weight:700;letter-spacing:-1px;}
.chip-logo {display:inline-flex;align-items:center;justify-content:center;background:#EFE2D0;border:1px solid var(--line);border-radius:13px;padding:5px;}
.hero {position:relative;text-align:center;padding:76px 8% 22px;overflow:hidden;animation:appear .45s ease-out;}
.hero h1 {font-size:clamp(36px,5.3vw,66px);font-weight:600;line-height:1.08;letter-spacing:-.055em;margin:18px 0 24px;}
.hero p {max-width:650px;margin:auto;font-size:clamp(15px,1.5vw,19px);line-height:1.8;color:#655748;}
.eyebrow {font-size:11px;letter-spacing:1.8px;text-transform:uppercase;color:var(--muted);}
.circuit {position:absolute;width:120px;opacity:.48;pointer-events:none;}
.annotation {font-family:Caveat,cursive;font-size:23px;color:var(--muted);text-align:right;margin:48px 0 4px;}
.demo {border:1px solid var(--line);border-radius:15px;overflow:hidden;background:var(--paper);box-shadow:0 16px 40px #76532b0c;}
.demo-bar {padding:12px 16px;border-bottom:1px solid var(--line);font-size:12px;color:var(--muted);}
.demo-grid {display:grid;grid-template-columns:26% 1fr;min-height:240px;}
.demo-side {background:#F1E6D8;padding:22px 16px;border-right:1px solid var(--line);font-size:12px;}
.demo-side a {color:#526044;text-decoration:underline;overflow-wrap:anywhere;}
.demo-main {padding:28px;text-align:center;}
.demo-main h2,.welcome h1 {font-size:clamp(26px,3vw,38px);font-weight:600;letter-spacing:-.04em;}
.demo-input {border:1px solid var(--line);border-radius:10px;padding:13px;text-align:left;color:var(--muted);margin-top:24px;font-size:13px;}
.feature {padding:18px 0;}.feature h3 {font-size:17px;}.feature p {font-size:14px;color:var(--muted);line-height:1.7;}
.welcome {text-align:center;padding:52px 12px 25px;animation:appear .35s ease-out;}.welcome p,.fineprint {color:var(--muted);font-size:13px;text-align:center;}
[data-testid="stChatMessage"] {background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:16px;animation:appear .25s ease-out;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#EFE2D0;}
[data-testid="stChatInput"], [data-testid="stChatInput"] textarea {background:var(--paper);color:var(--ink);border-radius:12px;}
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {background:var(--cream);}
[data-testid="stExpander"] details {background:var(--paper);border-color:var(--line);color:var(--ink);}
[data-testid="stCodeBlock"] pre, code {font-family:'JetBrains Mono',monospace;}
[data-testid="stCodeBlock"] pre {background:#F0E5D7!important;color:#35462C!important;}
[data-testid="stCaptionContainer"] p {color:var(--muted);}
@keyframes appear {from {opacity:0;transform:translateY(5px)}to {opacity:1;transform:translateY(0)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important;}}
@media(max-width:650px){.hero{padding:36px 4% 20px}.circuit{display:none}.demo-grid{grid-template-columns:1fr}.demo-side{border-right:0;border-bottom:1px solid var(--line)}.demo-main{padding:18px}.welcome{padding-top:25px}}
</style>'''

@st.cache_resource(show_spinner='Loading Liberty knowledge base...')
def load_rag():
    from rag import LibertyRAG
    return LibertyRAG()


def navigate(page):
    st.session_state.page = page


def new_chat():
    st.session_state.messages = []
    st.session_state.pop('pending', None)


def queue_question(question):
    st.session_state.pending = question
    navigate('chat')


def brand():
    st.markdown(f'<div class="brand"><span class="chip-logo">{CHIP}</span>DotLib AI<span style="color:#768363">.</span></div>', unsafe_allow_html=True)


def landing():
    a,b,c = st.columns([3,2,2])
    with a: brand()
    with b: st.button('How it works', key='nav_how', on_click=lambda: st.session_state.update(show_pipeline=True))
    with c: st.button('Launch assistant ↗', type='primary', key='nav_launch', on_click=navigate, args=('chat',))
    st.markdown('''<div class="hero"><svg class="circuit" style="left:0;bottom:0" viewBox="0 0 120 120" fill="none" stroke="#768363" stroke-width="1.5"><rect x="22" y="30" width="55" height="55" rx="8"/><rect x="34" y="42" width="31" height="31" rx="4"/><path d="M22 42H8V10M22 60H0M22 76H8v35M77 42h20V10h20M77 60h43M77 76h20v35h20"/></svg><svg class="circuit" style="right:0;top:35px" viewBox="0 0 120 120" fill="none" stroke="#768363" stroke-width="1.5"><path d="M120 10H70v24H35v30H10M120 28H85v24H55v30H25M120 50H100v50H60v20H30"/><circle cx="10" cy="64" r="4"/><circle cx="25" cy="82" r="4"/></svg><div class="eyebrow">An intelligent Liberty reference companion</div><h1>Understand Liberty.<br>One question at a time.</h1><p>From a single attribute to complex timing models, explore the Liberty Reference Manual through simple conversations and documentation-grounded answers.</p></div>''', unsafe_allow_html=True)
    _,a,b,_ = st.columns([1,1.4,1.4,1])
    with a: st.button('Start exploring', type='primary', key='hero_launch', use_container_width=True, on_click=navigate, args=('chat',))
    with b: st.button('See how it works ↓', key='hero_how', use_container_width=True, on_click=lambda: st.session_state.update(show_pipeline=True))
    st.markdown(f'<p class="fineprint">Built for semiconductor design and EDA.<br>Powered by RAG · Liberty Reference Manual {config.MANUAL_VERSION}</p>', unsafe_allow_html=True)
    if st.session_state.get('show_pipeline'):
        with st.container(border=True):
            st.subheader('Behind every answer')
            stages = {'01 · Ask':'Submit a natural-language question about Liberty.', '02 · Retrieve':'Find relevant entries using semantic, keyword and exact matching.', '03 · Generate':'Supply retrieved context to the language model.', '04 · Reference':'Inspect retrieved source details and original excerpts.'}
            stage = st.radio('Explore the pipeline', list(stages), horizontal=True)
            st.write(stages[stage])
            st.button('Close overview', on_click=lambda: st.session_state.update(show_pipeline=False))
    st.markdown(f'''<div class="annotation">↙ Your reference manual, reimagined.</div><div class="demo"><div class="demo-bar"><span style="color:#E68171">●</span> <span style="color:#E8B850">●</span> <span style="color:#86A376">●</span> &nbsp; DotLib AI — Assistant preview</div><div class="demo-grid"><div class="demo-side"><strong>DotLib AI</strong><p style="margin-top:24px;font-size:10px;letter-spacing:1px">EXPLORE THE MANUAL</p><a href="{MANUAL_URL}" target="_blank" rel="noopener noreferrer">Liberty Reference Manual ↗</a><p style="font-size:11px">{config.MANUAL_VERSION}</p></div><div class="demo-main">{CHIP}<h2>What would you like to understand?</h2><p class="fineprint">Technical knowledge, made accessible.</p><div class="demo-input">What is timing_sense in Liberty?</div></div></div></div>''', unsafe_allow_html=True)
    st.button('Try this question ↗', key='demo_question', on_click=queue_question, args=(EXAMPLES[0][1],))
    for col,(icon,title,body) in zip(st.columns(3), [('⌘','Ask naturally.','Explore attributes, syntax, groups and timing models without manually searching the documentation.'),('◎','Find relevant context.','Hybrid retrieval combines semantic, keyword and exact matching.'),('▤','Follow the source.','Inspect manual references and original excerpts alongside your answers.')]):
        with col: st.markdown(f'<div class="feature"><span style="color:#768363;font-size:26px">{icon}</span><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)
    st.divider()
    st.caption('DotLib AI · A smarter way to explore Liberty.')


def render_sources(sources, expanded=False):
    with st.expander(f'Retrieved source references ({len(sources)})', expanded=expanded):
        for src in sources:
            st.markdown(f"**[{src['id']}] {src['name']}** · {src['kind']}  \nLiberty Reference Manual {src['manual_version']} · {src['chapter']} · Page {src['page']} · Anchor `{src['anchor']}`  \nParent group: {src['parent_group']}")
            if src['member_of']:
                st.caption('Listed as a member in: ' + src['member_of'])
            with st.popover('View manual text'):
                st.text(src['text'])
        st.link_button('Open reference manual ↗', MANUAL_URL)


def render_answer(message, index):
    if message.get('failed'):
        st.warning(message['content'])
    else:
        st.markdown(message['content'])
    if message.get('sources'):
        render_sources(message['sources'], expanded=message.get('failed', False))
    # Native code blocks have a clipboard control. A plain-text code block
    # inside this popover provides the same control for the entire answer.
    with st.popover('Copy answer'):
        st.caption('Use the copy icon in the upper-right corner to copy the full answer as Markdown.')
        st.code(message['content'], language=None)


def chat():
    with st.sidebar:
        brand()
        st.button('＋ New chat', type='primary', use_container_width=True, on_click=new_chat)
        st.button('⌂ Back to home', use_container_width=True, on_click=navigate, args=('home',), key='side_home')
        st.divider()
        st.caption('EXPLORE THE MANUAL')
        st.link_button('Liberty Reference Manual ↗', MANUAL_URL, use_container_width=True)
        st.caption(config.MANUAL_VERSION)
        st.divider()
        st.caption('● Reference knowledge base · Hybrid retrieval')
    a,b = st.columns([4,1])
    with a: st.markdown('**DotLib AI · Reference assistant**')
    with b: st.button('Home ↗', on_click=navigate, args=('home',), key='chat_home')
    st.divider()
    messages = st.session_state.messages
    if not messages:
        st.markdown(f'<div class="welcome"><span class="chip-logo">{CHIP}</span><h1>What would you like to understand?</h1><p>Ask anything about the Liberty file format.</p></div>', unsafe_allow_html=True)
        for i in range(0,len(EXAMPLES),2):
            for col,(title,question) in zip(st.columns(2),EXAMPLES[i:i+2]):
                with col: st.button(f'{title} — {question}', key=f'example_{title}', use_container_width=True, on_click=queue_question, args=(question,))
    for i,message in enumerate(messages):
        with st.chat_message(message['role']):
            if message['role']=='assistant': render_answer(message,i)
            else: st.markdown(message['content'])
    question = st.chat_input('Ask DotLib AI about an attribute or group...', max_chars=config.MAX_QUERY_LENGTH)
    pending = st.session_state.pop('pending',None)
    question = (question or pending or '').strip()
    st.caption('AI-generated answers may contain errors. Verify with the manual references.')
    if not question: return
    messages.append({'role':'user','content':question})
    with st.chat_message('user'): st.markdown(question)
    with st.chat_message('assistant'):
        status = st.empty()
        sources,failed = [],False
        try:
            rag = load_rag()
            with st.spinner('Searching the manual...'):
                answer,sources = rag.ask(question,on_status=lambda text:status.info(text))
        except LLMServiceError as error:
            failed = True
            sources = error.sources
            answer = (f'**The answer could not be generated.** {error.user_message}\n\n' + ('The manual excerpts that were retrieved for your question are shown below, so you can still read the source text.' if sources else ''))
            if error.kind in ('rate_limit','unavailable','timeout','network'):
                answer += '\n\nThis is usually temporary; please try again in a moment.'
        except Exception as error:
            failed = True
            answer = f'The request failed: {error}'
        finally:
            status.empty()
        message = {'role':'assistant','content':answer,'sources':sources,'failed':failed}
        messages.append(message)
    # Re-render to remove the welcome cards after the first answer.
    st.rerun()


def main():
    st.session_state.setdefault('page','home')
    st.session_state.setdefault('messages',[])
    st.markdown(CSS, unsafe_allow_html=True)
    if st.session_state.page == 'home':
        st.markdown('<style>[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {display:none!important;}</style>', unsafe_allow_html=True)
        landing()
    else:
        chat()


if __name__ == '__main__':
    main()
