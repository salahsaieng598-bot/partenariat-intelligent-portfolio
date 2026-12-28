import type { PropsWithChildren, ReactNode } from 'react'
import { Check } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { Badge } from '@/components/ui/badge'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { cn } from '@/lib/utils'

type Tone = 'neutral' | 'accent' | 'success' | 'warning'

const toneToBadge: Record<
  Tone,
  'muted' | 'default' | 'success' | 'warning' | 'outline'
> = {
  neutral: 'muted',
  accent: 'default',
  success: 'success',
  warning: 'warning',
}

export function StatusBadge(props: { tone?: Tone; children: ReactNode }) {
  return <Badge variant={toneToBadge[props.tone ?? 'neutral']}>{props.children}</Badge>
}

export function InitialsAvatar(props: {
  name?: string | null
  size?: 'sm' | 'md' | 'lg'
  className?: string
}) {
  const initials =
    (props.name ?? '')
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((word) => word[0]?.toUpperCase())
      .join('') || '?'
  const sizeClass =
    props.size === 'lg'
      ? 'size-16 text-xl rounded-2xl'
      : props.size === 'sm'
        ? 'size-9 text-xs rounded-lg'
        : 'size-12 text-base rounded-xl'
  return (
    <div
      aria-hidden
      className={cn(
        'bg-primary/10 text-primary ring-primary/15 flex shrink-0 items-center justify-center font-semibold ring-1',
        sizeClass,
        props.className,
      )}
    >
      {initials}
    </div>
  )
}

export function SignalChip(props: {
  icon?: ReactNode
  label: ReactNode
  tone?: Tone | 'muted'
}) {
  const tone = props.tone ?? 'muted'
  const toneClass: Record<string, string> = {
    muted: 'bg-muted text-muted-foreground border-transparent',
    neutral: 'bg-muted text-muted-foreground border-transparent',
    accent: 'bg-primary/10 text-primary border-transparent',
    success: 'bg-success/12 text-success border-transparent',
    warning: 'bg-warning/12 text-warning border-transparent',
  }
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium',
        toneClass[tone],
      )}
    >
      {props.icon ? <span className="[&_svg]:size-3.5">{props.icon}</span> : null}
      {props.label}
    </span>
  )
}

export function ProfileField(props: { label: string; value: ReactNode }) {
  return (
    <div className="space-y-1">
      <dt className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
        {props.label}
      </dt>
      <dd className="text-sm leading-snug font-medium break-words">{props.value}</dd>
    </div>
  )
}

export function resolveOfferLifecycle(input: {
  publicationStatus?: string | null
  status?: string | null
  state?: string | null
}): { label: string; tone: Tone; step: number } {
  const publication = String(input.publicationStatus ?? '').toLowerCase()
  if (publication === 'published') return { label: 'Publiee', tone: 'success', step: 3 }
  if (publication === 'closed') return { label: 'Cloturee', tone: 'neutral', step: 4 }
  const ready =
    input.status === 'ready' ||
    input.state === 'offer_review' ||
    input.state === 'complete'
  if (ready) return { label: 'Prete', tone: 'accent', step: 2 }
  return { label: 'Brouillon', tone: 'warning', step: 1 }
}

export function OfferLifecycleBadge(input: {
  publicationStatus?: string | null
  status?: string | null
  state?: string | null
}) {
  const { label, tone } = resolveOfferLifecycle(input)
  return <StatusBadge tone={tone}>{label}</StatusBadge>
}

export function PageHeader(props: {
  eyebrow: string
  title: string
  description: string
  aside?: ReactNode
  lead?: ReactNode
  signal?: string
  highlights?: ReadonlyArray<{ label: string; value: string }>
}) {
  return (
    <header className="border-border bg-card relative overflow-hidden rounded-2xl border p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-5">
        <div className="flex min-w-0 items-start gap-4">
          {props.lead ? <div className="mt-0.5">{props.lead}</div> : null}
          <div className="max-w-2xl">
            <span className="text-muted-foreground text-xs font-semibold tracking-[0.16em] uppercase">
              {props.eyebrow}
            </span>
            <h1 className="mt-2 text-2xl font-semibold tracking-tight text-balance sm:text-[1.75rem]">
              {props.title}
            </h1>
            <p className="text-muted-foreground mt-2.5 text-sm leading-relaxed sm:text-[0.95rem]">
              {props.description}
            </p>
          </div>
        </div>
        {props.aside ? (
          <div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
            {props.aside}
          </div>
        ) : null}
      </div>

      {props.highlights?.length ? (
        <div className="mt-6 grid gap-3 sm:grid-cols-3">
          {props.highlights.map((item) => (
            <div
              key={item.label}
              className="border-border bg-background/50 rounded-xl border p-3.5"
            >
              <span className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                {item.label}
              </span>
              <p className="mt-1.5 text-sm font-medium">{item.value}</p>
            </div>
          ))}
        </div>
      ) : null}

      {props.signal ? (
        <p className="text-muted-foreground mt-5 text-xs leading-relaxed italic">
          {props.signal}
        </p>
      ) : null}
    </header>
  )
}

export function SectionCard(
  props: PropsWithChildren<{
    title: string
    subtitle?: string
    actions?: ReactNode
    tone?: 'default' | 'accent' | 'contrast'
  }>,
) {
  return (
    <Card
      className={cn(
        'gap-0 py-0',
        props.tone === 'accent' && 'border-primary/30 bg-primary/[0.03]',
        props.tone === 'contrast' && 'bg-secondary',
      )}
    >
      <CardHeader className="flex flex-row items-start justify-between gap-3 border-b py-4">
        <div className="space-y-1">
          <CardTitle className="text-base">{props.title}</CardTitle>
          {props.subtitle ? (
            <CardDescription>{props.subtitle}</CardDescription>
          ) : null}
        </div>
        {props.actions ? <div className="shrink-0">{props.actions}</div> : null}
      </CardHeader>
      <CardContent className="py-5">{props.children}</CardContent>
    </Card>
  )
}

export function MetricStrip(props: {
  items: Array<{ label: string; value: string | number }>
}) {
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {props.items.map((item) => (
        <div
          key={item.label}
          className="border-border bg-card rounded-xl border p-4"
        >
          <span className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
            {item.label}
          </span>
          <p className="mt-2 font-mono text-xl font-semibold tabular-nums">
            {item.value}
          </p>
        </div>
      ))}
    </div>
  )
}

export function EmptyState(props: {
  title: string
  body: string
  action?: ReactNode
  icon?: ReactNode
}) {
  return (
    <div className="border-border flex flex-col items-center justify-center rounded-lg border border-dashed px-6 py-10 text-center">
      {props.icon ? (
        <div className="text-muted-foreground mb-3">{props.icon}</div>
      ) : null}
      <h3 className="text-sm font-semibold">{props.title}</h3>
      <p className="text-muted-foreground mt-1 max-w-md text-sm leading-relaxed">
        {props.body}
      </p>
      {props.action ? <div className="mt-4">{props.action}</div> : null}
    </div>
  )
}

export function MarkdownBlock(props: { content: string }) {
  return (
    <div className="markdown-content text-sm leading-relaxed">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{props.content}</ReactMarkdown>
    </div>
  )
}

export function DefinitionList(props: {
  items: Array<{ label: string; value: ReactNode }>
}) {
  return (
    <dl className="grid gap-3 sm:grid-cols-2">
      {props.items.map((item) => (
        <div key={item.label} className="space-y-1">
          <dt className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
            {item.label}
          </dt>
          <dd className="text-sm leading-snug break-words">{item.value}</dd>
        </div>
      ))}
    </dl>
  )
}

export function WorkflowRail(props: {
  title: string
  caption: string
  steps: ReadonlyArray<{
    label: string
    caption: string
    state: 'done' | 'active' | 'upcoming'
  }>
}) {
  return (
    <Card className="gap-0 py-0">
      <CardHeader className="flex flex-row items-start justify-between gap-3 border-b py-4">
        <div className="space-y-1">
          <CardTitle className="text-base">{props.title}</CardTitle>
          <CardDescription>{props.caption}</CardDescription>
        </div>
      </CardHeader>
      <CardContent className="py-5">
        <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {props.steps.map((step, index) => (
            <li key={step.label} className="relative flex gap-3">
              <div
                className={cn(
                  'flex size-7 shrink-0 items-center justify-center rounded-full border text-xs font-semibold tabular-nums',
                  step.state === 'done' &&
                    'border-transparent bg-primary text-primary-foreground',
                  step.state === 'active' &&
                    'border-primary text-primary ring-primary/20 ring-4',
                  step.state === 'upcoming' &&
                    'border-border text-muted-foreground',
                )}
              >
                {step.state === 'done' ? (
                  <Check className="size-4" />
                ) : (
                  String(index + 1).padStart(2, '0')
                )}
              </div>
              <div className="min-w-0">
                <p
                  className={cn(
                    'text-sm font-medium',
                    step.state === 'upcoming' && 'text-muted-foreground',
                  )}
                >
                  {step.label}
                </p>
                <p className="text-muted-foreground mt-0.5 text-xs leading-snug">
                  {step.caption}
                </p>
              </div>
            </li>
          ))}
        </ol>
      </CardContent>
    </Card>
  )
}
