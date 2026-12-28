import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Building2,
  CalendarDays,
  ExternalLink,
  FileText,
  Paperclip,
  Send,
  Undo2,
} from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  DefinitionList,
  EmptyState,
  InitialsAvatar,
  MetricStrip,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { useBusinessWorkspace } from '@/hooks/useBusinessWorkspace'
import type { SentSubmission, SubmissionAttachment } from '@/types/api'

/** Candidate-facing lifecycle labels for one sent submission. */
const STATUS_LABELS: Record<string, string> = {
  received: 'Envoyee',
  en_revue: 'En revue',
  acceptee: 'Acceptee',
  refusee: 'Refusee',
  retiree: 'Retiree',
}

const STATUS_TONES: Record<string, 'success' | 'warning' | 'neutral' | 'accent'> = {
  received: 'accent',
  en_revue: 'warning',
  acceptee: 'success',
  refusee: 'neutral',
  retiree: 'neutral',
}

const FILTERS: { key: string; label: string; statuses: string[] }[] = [
  { key: 'toutes', label: 'Toutes', statuses: [] },
  { key: 'attente', label: 'En attente', statuses: ['received', 'en_revue'] },
  { key: 'acceptee', label: 'Acceptees', statuses: ['acceptee'] },
  { key: 'refusee', label: 'Refusees', statuses: ['refusee'] },
  { key: 'retiree', label: 'Retirees', statuses: ['retiree'] },
]

const WITHDRAWABLE_STATUSES = new Set(['received', 'en_revue'])

export function MySubmissionsPage(props: { authToken: string | null }) {
  const workspace = useBusinessWorkspace(props.authToken)
  const [searchParams, setSearchParams] = useSearchParams()
  const [detail, setDetail] = useState<SentSubmission | null>(null)
  const [withdrawingId, setWithdrawingId] = useState<string | null>(null)

  const activeFilter =
    FILTERS.find((item) => item.key === (searchParams.get('statut') ?? 'toutes')) ??
    FILTERS[0]

  const filtered = useMemo(() => {
    if (!activeFilter.statuses.length) return workspace.sentSubmissions
    return workspace.sentSubmissions.filter((item) =>
      activeFilter.statuses.includes(item.status),
    )
  }, [workspace.sentSubmissions, activeFilter])

  const pending = workspace.sentSubmissions.filter((item) =>
    WITHDRAWABLE_STATUSES.has(item.status),
  ).length
  const accepted = workspace.sentSubmissions.filter(
    (item) => item.status === 'acceptee',
  ).length
  const refused = workspace.sentSubmissions.filter(
    (item) => item.status === 'refusee',
  ).length

  const handleWithdraw = async (submission: SentSubmission) => {
    setWithdrawingId(submission.submission_id)
    const updated = await workspace.updateSubmissionStatus(
      submission.submission_id,
      'retiree',
    )
    setWithdrawingId(null)
    if (updated) {
      toast.success('Candidature retiree', {
        description: `Votre dossier pour "${submission.offer_title ?? 'cette offre'}" est retire.`,
      })
    } else {
      toast.error('Retrait impossible', {
        description: workspace.error ?? 'Reessayez dans un instant.',
      })
    }
  }

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Mes soumissions"
        title="Candidatures envoyees"
        description="Le miroir de vos candidatures : ou en est chaque dossier envoye a une offre d'une autre entreprise."
        aside={<StatusBadge tone="accent">Perspective candidat</StatusBadge>}
      />

      <MetricStrip
        items={[
          { label: 'Envoyees', value: workspace.sentSubmissions.length },
          { label: 'En attente', value: pending },
          { label: 'Acceptees', value: accepted },
          { label: 'Refusees', value: refused },
        ]}
      />

      <SectionCard
        title="Suivi des candidatures"
        subtitle="Filtrez par statut, ouvrez votre dossier, retirez une candidature tant qu'aucune decision n'est prise."
        actions={
          <div className="flex flex-wrap gap-1.5">
            {FILTERS.map((filter) => (
              <Button
                key={filter.key}
                size="sm"
                variant={filter.key === activeFilter.key ? 'default' : 'outline'}
                onClick={() =>
                  setSearchParams(filter.key === 'toutes' ? {} : { statut: filter.key })
                }
              >
                {filter.label}
              </Button>
            ))}
          </div>
        }
      >
        {workspace.sentSubmissionsPending ? (
          <p className="text-muted-foreground text-sm">Chargement des candidatures...</p>
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={<Send className="size-6" />}
            title={
              workspace.sentSubmissions.length === 0
                ? 'Aucune candidature envoyee'
                : 'Aucune candidature pour ce filtre'
            }
            body="Explorez le marche pour postuler aux offres publiees par les autres entreprises."
            action={
              <Button asChild variant="outline">
                <Link to="/marche">Explorer le marche</Link>
              </Button>
            }
          />
        ) : (
          <div className="space-y-3">
            {filtered.map((submission) => (
              <SentSubmissionCard
                key={submission.submission_id}
                submission={submission}
                withdrawing={withdrawingId === submission.submission_id}
                onOpenDetail={() => setDetail(submission)}
                onWithdraw={() => void handleWithdraw(submission)}
              />
            ))}
          </div>
        )}
      </SectionCard>

      <SentSubmissionDialog submission={detail} onClose={() => setDetail(null)} />
    </div>
  )
}

function SentSubmissionCard(props: {
  submission: SentSubmission
  withdrawing: boolean
  onOpenDetail: () => void
  onWithdraw: () => void
}) {
  const { submission } = props
  const attachments = readAttachments(submission)
  const canWithdraw = WITHDRAWABLE_STATUSES.has(submission.status)

  return (
    <article className="border-border bg-card rounded-xl border p-4">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="flex min-w-0 items-start gap-3">
          <InitialsAvatar name={submission.offer_owner_name || 'Entreprise'} />
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold">
              {submission.offer_title || 'Offre'}
            </p>
            <p className="text-muted-foreground text-xs">
              {submission.offer_owner_name || 'Entreprise emettrice'} · envoyee le{' '}
              {String(submission.created_at).slice(0, 10)}
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              <StatusBadge tone={STATUS_TONES[submission.status] ?? 'neutral'}>
                {STATUS_LABELS[submission.status] ?? submission.status}
              </StatusBadge>
              <SignalChip
                tone={submission.completeness_status === 'complete' ? 'success' : 'muted'}
                label={`Dossier ${submission.completeness_status}`}
              />
              <SignalChip
                tone={submission.risk_level === 'low' ? 'success' : 'warning'}
                label={`Risque ${submission.risk_level ?? 'low'}`}
              />
              {attachments.length ? (
                <SignalChip icon={<Paperclip />} label={`${attachments.length} fichier(s)`} />
              ) : null}
              {submission.offer_deadline ? (
                <SignalChip
                  tone="warning"
                  icon={<CalendarDays />}
                  label={`Echeance ${submission.offer_deadline}`}
                />
              ) : null}
            </div>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <Button asChild size="sm" variant="outline">
            <Link to={`/marche/offres/${encodeURIComponent(submission.offre_id)}`}>
              <ExternalLink className="size-4" />
              Voir l'offre
            </Link>
          </Button>
          {submission.offer_owner_enterprise_id ? (
            <Button asChild size="sm" variant="outline">
              <Link
                to={`/entreprise/${encodeURIComponent(submission.offer_owner_enterprise_id)}`}
              >
                <Building2 className="size-4" />
                Entreprise
              </Link>
            </Button>
          ) : null}
          <Button size="sm" variant="outline" onClick={props.onOpenDetail}>
            <FileText className="size-4" />
            Mon dossier
          </Button>
          {canWithdraw ? (
            <Button
              size="sm"
              variant="ghost"
              disabled={props.withdrawing}
              onClick={props.onWithdraw}
            >
              <Undo2 className="size-4" />
              {props.withdrawing ? 'Retrait...' : 'Retirer'}
            </Button>
          ) : null}
        </div>
      </div>
    </article>
  )
}

function SentSubmissionDialog(props: {
  submission: SentSubmission | null
  onClose: () => void
}) {
  const submission = props.submission
  const payload = (submission?.payload ?? {}) as Record<string, unknown>
  const attachments = submission ? readAttachments(submission) : []

  return (
    <Dialog
      open={Boolean(submission)}
      onOpenChange={(open) => (!open ? props.onClose() : undefined)}
    >
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-xl">
        {submission ? (
          <>
            <DialogHeader>
              <DialogTitle>Mon dossier envoye</DialogTitle>
              <DialogDescription>
                {submission.offer_title || 'Offre'} ·{' '}
                {STATUS_LABELS[submission.status] ?? submission.status}
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-4">
              <section>
                <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                  Motivation
                </p>
                <p className="mt-1 text-sm leading-relaxed">
                  {submission.motivation || 'Non renseignee.'}
                </p>
              </section>

              <DefinitionList
                items={[
                  {
                    label: 'Budget propose',
                    value: submission.proposed_budget_text || '-',
                  },
                  { label: 'Completude', value: submission.completeness_status },
                  { label: 'Risque evalue', value: submission.risk_level ?? 'low' },
                  {
                    label: 'Contact',
                    value: String(payload['contact_email'] ?? '') || '-',
                  },
                ]}
              />

              <section>
                <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                  Documents envoyes
                </p>
                {attachments.length ? (
                  <ul className="mt-1.5 space-y-1.5">
                    {attachments.map((file) => (
                      <li
                        key={`${file.category}-${file.name}`}
                        className="border-border bg-background/40 flex items-center gap-2 rounded-lg border px-3 py-2 text-sm"
                      >
                        <Paperclip className="text-muted-foreground size-4" />
                        <span className="truncate">{file.name}</span>
                        <Badge variant="secondary" className="ml-auto normal-case">
                          {file.category}
                        </Badge>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-muted-foreground mt-1 text-sm">
                    Aucun document joint a cette candidature.
                  </p>
                )}
              </section>

              {submission.completeness_missing.length ? (
                <section>
                  <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                    Elements manquants signales
                  </p>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {submission.completeness_missing.map((item) => (
                      <Badge key={item} variant="warning">
                        {item}
                      </Badge>
                    ))}
                  </div>
                </section>
              ) : null}
            </div>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  )
}

function readAttachments(submission: SentSubmission): SubmissionAttachment[] {
  const payload = (submission.payload ?? {}) as Record<string, unknown>
  const value = payload['attachments']
  if (!Array.isArray(value)) return []
  return value
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object')
    .map((item) => ({
      category: String(item.category ?? 'document'),
      name: String(item.name ?? 'fichier'),
      size: typeof item.size === 'number' ? item.size : null,
      content_type: typeof item.content_type === 'string' ? item.content_type : null,
    }))
}
