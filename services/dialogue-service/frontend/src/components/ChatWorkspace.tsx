import { useEffect, useRef, useState } from 'react'
import { Bot, MessagesSquare, SendHorizontal } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { EmptyState, MarkdownBlock } from '@/components/shared'
import { cn } from '@/lib/utils'
import type { TranscriptEntry } from '@/types/api'

export function ChatWorkspace(props: {
  panelTitle: string
  panelSubtitle: string
  messages: TranscriptEntry[]
  pending: boolean
  error: string | null
  placeholder: string
  submitLabel: string
  onSubmit: (message: string) => Promise<void> | void
  quickActions?: Array<{ label: string; prompt: string }>
  className?: string
}) {
  const [draft, setDraft] = useState('')
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const node = scrollRef.current
    if (node) {
      node.scrollTop = node.scrollHeight
    }
  }, [props.messages.length, props.pending])

  const handleSubmit = async () => {
    const nextMessage = draft.trim()
    if (!nextMessage || props.pending) {
      return
    }
    setDraft('')
    await props.onSubmit(nextMessage)
  }

  const isEmpty = props.messages.length === 0

  return (
    <div
      className={cn(
        'border-border bg-card flex min-h-[34rem] flex-col overflow-hidden rounded-2xl border shadow-xs',
        props.className,
      )}
    >
      <header className="flex items-center gap-3 border-b px-5 py-4">
        <div className="bg-primary/10 text-primary flex size-9 items-center justify-center rounded-lg">
          <Bot className="size-5" />
        </div>
        <div className="min-w-0">
          <h2 className="truncate text-sm font-semibold">{props.panelTitle}</h2>
          <p className="text-muted-foreground truncate text-xs">{props.panelSubtitle}</p>
        </div>
      </header>

      {/* Transcript — fills available height, scrolls internally. */}
      <div
        ref={scrollRef}
        className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-6"
      >
        {isEmpty ? (
          <div className="flex h-full items-center justify-center">
            <EmptyState
              icon={<MessagesSquare className="size-6" />}
              title="Conversation prete"
              body={props.placeholder}
            />
          </div>
        ) : (
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-6">
            {props.messages.map((message) => (
              <ChatMessage key={message.id} message={message} />
            ))}
            {props.pending ? (
              <div className="flex items-start gap-3">
                <AssistantAvatar />
                <div className="bg-muted text-muted-foreground mt-1 flex items-center gap-1.5 rounded-2xl px-4 py-3.5">
                  <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.3s]" />
                  <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.15s]" />
                  <span className="size-1.5 animate-bounce rounded-full bg-current" />
                </div>
              </div>
            ) : null}
          </div>
        )}
      </div>

      {/* Composer */}
      <div className="border-t px-4 py-4 sm:px-6">
        <div className="mx-auto w-full max-w-3xl space-y-3">
          {props.quickActions && props.quickActions.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {props.quickActions.map((action) => (
                <button
                  key={action.label}
                  type="button"
                  disabled={props.pending}
                  onClick={() => {
                    void props.onSubmit(action.prompt)
                  }}
                  className="border-border text-muted-foreground hover:border-primary/40 hover:text-foreground rounded-full border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50"
                >
                  {action.label}
                </button>
              ))}
            </div>
          ) : null}

          {props.error ? (
            <p className="text-destructive border-destructive/30 bg-destructive/10 rounded-lg border px-3 py-2 text-sm">
              {props.error}
            </p>
          ) : null}

          <div className="border-input focus-within:border-ring focus-within:ring-ring/30 bg-background rounded-2xl border shadow-xs transition-colors focus-within:ring-[3px]">
            <Textarea
              disabled={props.pending}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  void handleSubmit()
                }
              }}
              placeholder={props.placeholder}
              rows={2}
              value={draft}
              className="max-h-48 min-h-[3rem] resize-none border-0 bg-transparent px-4 py-3 text-[0.95rem] shadow-none focus-visible:ring-0"
            />
            <div className="flex items-center justify-between gap-3 px-3 pb-3">
              <span className="text-muted-foreground pl-1 text-xs">
                {props.pending
                  ? 'Traitement en cours...'
                  : 'Entrer pour envoyer · Shift+Entrer = nouvelle ligne'}
              </span>
              <Button
                size="sm"
                disabled={props.pending || draft.trim().length === 0}
                onClick={() => {
                  void handleSubmit()
                }}
              >
                <SendHorizontal className="size-4" />
                {props.submitLabel}
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function ChatMessage(props: { message: TranscriptEntry }) {
  const isUser = props.message.role === 'user'
  const time = new Date(props.message.createdAt).toLocaleTimeString('fr-FR', {
    hour: '2-digit',
    minute: '2-digit',
  })

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="bg-primary text-primary-foreground max-w-[82%] rounded-2xl rounded-br-md px-4 py-3 text-[0.95rem] leading-relaxed shadow-xs">
          <MarkdownBlock content={props.message.content} />
          <time
            dateTime={props.message.createdAt}
            className="text-primary-foreground/70 mt-1.5 block text-right font-mono text-[0.7rem]"
          >
            {time}
          </time>
        </div>
      </div>
    )
  }

  return (
    <div className="flex items-start gap-3">
      <AssistantAvatar />
      <div className="min-w-0 flex-1">
        <div className="mb-1 flex items-center gap-2">
          <span className="text-foreground text-xs font-semibold">Assistant</span>
          <time
            dateTime={props.message.createdAt}
            className="text-muted-foreground font-mono text-[0.7rem]"
          >
            {time}
          </time>
        </div>
        <div className="text-[0.95rem] leading-relaxed">
          <MarkdownBlock content={props.message.content} />
        </div>
      </div>
    </div>
  )
}

function AssistantAvatar() {
  return (
    <div className="bg-primary/10 text-primary mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg">
      <Bot className="size-4" />
    </div>
  )
}
