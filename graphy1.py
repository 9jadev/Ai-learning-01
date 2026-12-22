import re
import dotenv
from typing import TypedDict
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import START, END, StateGraph

dotenv.load_dotenv()

# Web search tool (reads TAVILY_API_KEY from .env). Returns the top 3 results.
web_search = TavilySearch(max_results=3)


class ContentState(TypedDict):
    topic: str
    draft: str
    score: int
    feedback: str
    revision_count: int


llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.7)

# Same model, but allowed to call the web search tool (used only by the writer)
writer_llm = llm.bind_tools([web_search])


def write_draft(state: ContentState):
    prompt = (f'Write a short paragraph about: {state['topic']}\n'
              'Use the web search tool to look up current, accurate facts first. '
              'Reply with only the final paragraph.')

    if state.get('feedback'):
        prompt += f'\n\nPrevious feedback to address: {state['feedback']}'

    messages = [HumanMessage(prompt)]

    # Tool loop: the model may ask for searches; we run them and send the
    # results back until it replies with the paragraph (max 3 search rounds)
    for _ in range(3):
        response = writer_llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break  # no more searches requested: this is the paragraph

        for call in response.tool_calls:
            print(f'  searching: {call['args'].get('query')}')
            result = web_search.invoke(call['args'])
            messages.append(ToolMessage(str(result), tool_call_id=call['id']))
    else:
        # Still asking for searches after 3 rounds: make it write with what it has
        response = llm.invoke(messages + [HumanMessage(
            'Stop searching and write the paragraph now.')])

    return {'draft': response.content, 'revision_count': state.get('revision_count', 0) + 1}


def review_draft(state: ContentState):
    prompt = f'''Rate this paragraph from 1-10 and give one sentence of feedback. be extremely strict.
    Paragraph: {state['draft']}
    
    Respond in exactly this format:
    Score: <number>
    Feedback: <text>'''

    response = llm.invoke(prompt)
    text = response.content

    # Parse with regex so small format drift (e.g. "**Score:** 7/10") doesn't crash
    score_match = re.search(r'Score\W*(\d+)', text)
    feedback_match = re.search(r'Feedback\W*(.+)', text)

    score = int(score_match.group(1)) if score_match else 0
    feedback = feedback_match.group(1).strip() if feedback_match else text.strip()

    return {'score': score, 'feedback': feedback}


def should_revise(state: ContentState):
    if state['score'] >= 10:
        return END
    if state['revision_count'] >= 3:
        return END

    return 'write_draft'


builder = StateGraph(ContentState)

builder.add_node(write_draft)
builder.add_node(review_draft)

builder.add_edge(START, 'write_draft')
builder.add_edge('write_draft', 'review_draft')
builder.add_conditional_edges('review_draft', should_revise)

graph = builder.compile()


def main():
    # Ask the user what to write about, then run the write/review loop
    topic = input('What should I write about? ').strip()
    if not topic:
        print('No topic given.')
        return

    result = graph.invoke({
        'topic': topic,
        'draft': '',
        'feedback': '',
        'score': 0,
        'revision_count': 0
    })

    print(f'\nFinal draft ({result['revision_count']} revision(s)):\n')
    print(result['draft'])
    print(f'\nFinal Score: {result['score']}')


if __name__ == '__main__':
    main()
