import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Building2,
  CalendarDays,
  Download,
  FileText,
  Inbox,
  Lock,
  Mail,
  Megaphone,
  MessageSquare,
  Paperclip,
  Phone,
  ScanSearch,
  ShieldAlert,
} from 'lucide-react'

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
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import {
  DefinitionList,
  EmptyState,
  MetricStrip,
  OfferLifecycleBadge,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { useBusinessWorkspace } from '@/hooks/useBusinessWorkspace'
import { FastApiClient } from '@/lib/api'
import type {
  BusinessOffer,
  Submission,
  SubmissionAnomalyShadow,
  SubmissionAttachment,
} from '@/types/api'

const completenessTone: Record<string, 'success' | 'warning' | 'neutral'> = {
  complete: 'success',
  partial: 'warning',
  incomplete: 'neutral',
}

const riskTone: Record<string, 'success' | 'warning' | 'neutral'> = {
  low: 'success',
  medium: 'warning',
  high: 'neutral',
}

type OpenOfferChat = (
  offer: BusinessOffer,
  options?: { publication?: boolean },
) => void

function payloadString(payload: Record<string, unknown>, key: string): string {
  const value = payload[key]
  return typeof value === 'string' ? value.trim() : ''
}

function payloadStringArray(payload: Record<string, unknown>, key: string): string[] {
  const value = payload[key]
  if (!Array.isArray(value)) return []
  return value.filter((item): item is string => typeof item === 'string' && item.trim() !== '')
}

function payloadAttachments(payload: Record<string, unknown>): SubmissionAttachment[] {
  const value = payload['attachments']
  if (!Array.isArray(value)) return []
  return value
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object')
    .map((item) => ({
      category: String(item.category ?? 'document'),
      name: String(item.name ?? 'fichier'),
      size: typeof item.size === 'number' ? item.size : null,
      content_type: typeof item.content_type === 'string' ? item.content_type : null,
      attachment_id: typeof item.attachment_id === 'string' ? item.attachment_id : null,
      storage_path: typeof item.storage_path === 'string' ? item.storage_path : null,
    }))
}

export function SubmissionsPage(props: {
  authToken: string | null
  onOpenOfferChat: OpenOfferChat
}) {
  const workspace = useBusinessWorkspace(props.authToken)
  const [selectedOffer, setSelectedOffer] = useState<BusinessOffer | null>(null)
  const [submissions, setSubmissions] = useState<Submission[]>([])
  const [submissionsPending, setSubmissionsPending] = useState(false)
  const [publishingId, setPublishingId] = useState<string | null>(null)
  const [detailSubmission, setDetailSubmission] = useState<Submission | null>(null)
  const [detailPending, setDetailPending] = useState(false)
  const [detailError, setDetailError] = useState<string | null>(null)
  const [searchParams] = useSearchParams()
  const preselectedRef = useRef(false)
  const detailClient = useRef(new FastApiClient()).current

  // Offer-centric entry: /soumissions?offre=<id> opens directly on that
  // offer's received applications (deep link from the Mes offres cards).
  const requestedOfferId = searchParams.get('offre')
  useEffect(() => {
    if (preselectedRef.current || !requestedOfferId || workspace.offers.length === 0) {
      return
    }
    const match = workspace.offers.find((offer) => offer.offre_id === requestedOfferId)
    if (match) {
      preselectedRef.current = true
      void selectOffer(match)
    }
    // selectOffer is stable enough for this one-shot preselection.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestedOfferId, workspace.offers])

  const handleDecision = async (submission: Submission, status: string) => {
    const updated = await workspace.updateSubmissionStatus(
      submission.submission_id,
      status,
    )
    if (!updated) return
    setSubmissions((previous) =>
      previous.map((item) =>
        item.submission_id === submission.submission_id ? { ...item, ...updated } : item,
      ),
    )
    setDetailSubmission((previous) =>
      previous && previous.submission_id === submission.submission_id
        ? { ...previous, ...updated }
        : previous,
    )
  }

  const publishedCount = workspace.offers.filter(
    (offer) => offer.publication_status === 'published',
  ).length
  const totalSubmissions = workspace.offers.reduce(
    (sum, offer) => sum + (offer.submissions_count ?? 0),
    0,
  )

  const selectOffer = async (offer: BusinessOffer) => {
    setSelectedOffer(offer)
    setSubmissionsPending(true)
    const result = await workspace.listSubmissions(offer.offre_id)
    setSubmissions(result)
    setSubmissionsPending(false)
  }

  const openSubmission = async (submission: Submission) => {
    setDetailSubmission(submission)
    setDetailPending(true)
    setDetailError(null)
    try {
      const detailed = await detailClient.getSubmission(
        submission.submission_id,
        props.authToken,
      )
      setDetailSubmission(detailed)
    } catch {
      setDetailError(
        "Le detail actualise n'a pas pu etre charge. Les donnees enregistrees restent affichees.",
      )
    } finally {
      setDetailPending(false)
    }
  }

  const handleClose = async (offer: BusinessOffer) => {
    setPublishingId(offer.offre_id)
    const updated = await workspace.closeOffer(offer.offre_id)
    if (updated && selectedOffer?.offre_id === offer.offre_id) {
      setSelectedOffer(updated)
    }
    setPublishingId(null)
  }

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Soumissions"
        title="Publication et candidatures partenaires"
        description="Publiez vos offres, fixez une echeance, et suivez les candidatures recues avec leur completude de dossier et leur niveau de risque."
        aside={<StatusBadge tone="accent">Espace proprietaire</StatusBadge>}
      />

      <MetricStrip
        items={[
          { label: 'Offres', value: workspace.offers.length },
          { label: 'Publiees', value: publishedCount },
          { label: 'Candidatures', value: totalSubmissions },
          {
            label: 'En revue',
            value: selectedOffer ? submissions.length : '-',
          },
        ]}
      />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <SectionCard
          title="Mes offres"
          subtitle="Selectionnez une offre pour lire ses candidatures."
        >
          {workspace.offersPending ? (
            <p className="text-muted-foreground text-sm">Chargement des offres...</p>
          ) : workspace.offers.length === 0 ? (
            <EmptyState
              icon={<Inbox className="size-6" />}
              title="Aucune offre persistee"
              body="Structurez une offre dans l'Assistant Offre, puis revenez ici pour la publier."
            />
          ) : (
            <div className="space-y-3">
              {workspace.offers.map((offer) => {
                const isSelected = selectedOffer?.offre_id === offer.offre_id
                const isPublished = offer.publication_status === 'published'
                const isClosed = offer.publication_status === 'closed'
                const canPublish = !isPublished && !isClosed
                return (
                  <div
                    key={offer.offre_id}
                    role="button"
                    tabIndex={0}
                    className={`rounded-xl border p-4 transition-colors cursor-pointer ${
                      isSelected
                        ? 'border-primary/50 bg-primary/[0.03] ring-primary/10 ring-2'
                        : 'border-border hover:border-primary/30'
                    }`}
                    onClick={() => {
                      void selectOffer(offer)
                    }}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault()
                        void selectOffer(offer)
                      }
                    }}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 flex-1 text-left">
                        <p className="truncate text-sm font-medium">{offer.title}</p>
                        <p className="text-muted-foreground mt-0.5 line-clamp-2 text-xs">
                          {offer.summary || 'Resume non disponible.'}
                        </p>
                      </div>
                      <OfferLifecycleBadge
                        publicationStatus={offer.publication_status}
                        status={offer.status}
                        state={offer.state}
                      />
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <SignalChip
                        tone={(offer.submissions_count ?? 0) > 0 ? 'accent' : 'muted'}
                        icon={<Inbox />}
                        label={`${offer.submissions_count ?? 0} candidature(s)`}
                      />
                      <SignalChip
                        icon={<FileText />}
                        label={`${offer.documents_count ?? 0} document(s)`}
                      />
                      {offer.submission_deadline ? (
                        <SignalChip
                          tone="warning"
                          icon={<CalendarDays />}
                          label={`Echeance ${offer.submission_deadline}`}
                        />
                      ) : null}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={(event) => {
                          event.stopPropagation()
                          props.onOpenOfferChat(offer)
                        }}
                      >
                        <MessageSquare className="size-4" />
                        Conversation
                      </Button>
                      {canPublish ? (
                        <Button
                          size="sm"
                          onClick={(event) => {
                            event.stopPropagation()
                            props.onOpenOfferChat(offer, { publication: true })
                          }}
                        >
                          <Megaphone className="size-4" />
                          Publier
                        </Button>
                      ) : isPublished ? (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={publishingId === offer.offre_id}
                          onClick={(event) => {
                            event.stopPropagation()
                            void handleClose(offer)
                          }}
                        >
                          <Lock className="size-4" />
                          Cloturer
                        </Button>
                      ) : (
                        <span className="text-muted-foreground text-xs">
                          Offre cloturee, retiree du marche.
                        </span>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </SectionCard>

        <SectionCard
          title={selectedOffer ? `Candidatures - ${selectedOffer.title}` : 'Candidatures'}
          subtitle="Cliquez une candidature pour ouvrir le dossier structure complet."
        >
          {!selectedOffer ? (
            <EmptyState
              icon={<Inbox className="size-6" />}
              title="Aucune offre selectionnee"
              body="Choisissez une offre a gauche pour afficher les candidatures recues."
            />
          ) : submissionsPending ? (
            <p className="text-muted-foreground text-sm">Chargement des candidatures...</p>
          ) : submissions.length === 0 ? (
            <EmptyState
              icon={<ShieldAlert className="size-6" />}
              title="Pas encore de candidature"
              body="Cette offre n'a recu aucune candidature pour le moment."
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Candidat</TableHead>
                  <TableHead>Dossier</TableHead>
                  <TableHead>Risque</TableHead>
                  <TableHead className="text-right">Budget</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {submissions.map((submission) => (
                  <TableRow
                    key={submission.submission_id}
                    className="hover:bg-muted/40 cursor-pointer"
                    onClick={() => void openSubmission(submission)}
                  >
                    <TableCell className="max-w-[14rem]">
                      {submission.applicant_enterprise_id ? (
                        <Link
                          to={`/entreprise/${encodeURIComponent(submission.applicant_enterprise_id)}`}
                          className="text-primary inline-flex items-center gap-1 font-medium hover:underline"
                          onClick={(event) => event.stopPropagation()}
                        >
                          <Building2 className="size-3.5" />
                          <span className="truncate">
                            {submission.applicant_name || 'Candidat'}
                          </span>
                        </Link>
                      ) : (
                        <p className="truncate font-medium">
                          {submission.applicant_name || 'Candidat anonyme'}
                        </p>
                      )}
                      <p className="text-muted-foreground truncate text-xs">
                        {submission.motivation || '-'}
                      </p>
                    </TableCell>
                    <TableCell>
                      <StatusBadge
                        tone={completenessTone[submission.completeness_status] ?? 'neutral'}
                      >
                        {submission.completeness_status}
                      </StatusBadge>
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <StatusBadge tone={riskTone[submission.risk_level ?? 'low'] ?? 'neutral'}>
                          {submission.risk_level ?? 'low'}
                        </StatusBadge>
                        <span className="text-muted-foreground font-mono text-xs tabular-nums">
                          {typeof submission.risk_score === 'number'
                            ? submission.risk_score.toFixed(2)
                            : '-'}
                        </span>
                      </div>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums">
                      {submission.proposed_budget_text || '-'}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </SectionCard>
      </div>

      <SubmissionDetailDialog
        authToken={props.authToken}
        submission={detailSubmission}
        pending={detailPending}
        error={detailError}
        onClose={() => {
          setDetailSubmission(null)
          setDetailError(null)
        }}
        onDecide={(submission, status) => void handleDecision(submission, status)}
      />
    </div>
  )
}

const OWNER_STATUS_LABELS: Record<string, string> = {
  received: 'Recue',
  en_revue: 'En revue',
  acceptee: 'Acceptee',
  refusee: 'Refusee',
  retiree: 'Retiree par le candidat',
}
const DECIDABLE_STATUSES = new Set(['received', 'en_revue'])

function SubmissionDetailDialog(props: {
  authToken: string | null
  submission: Submission | null
  pending?: boolean
  error?: string | null
  onClose: () => void
  onDecide?: (submission: Submission, status: string) => void
}) {
  const submission = props.submission
  const payload = (submission?.payload ?? {}) as Record<string, unknown>
  const contactName = payloadString(payload, 'contact_name')
  const contactEmail = payloadString(payload, 'contact_email')
  const contactPhone = payloadString(payload, 'contact_phone')
  const referencesText = payloadString(payload, 'references_text')
  const certifications = payloadStringArray(payload, 'certifications')
  const attachments = payloadAttachments(payload)
  const missing = submission?.completeness_missing ?? []
  const riskFlags = submission?.risk_flags ?? []
  const anomalyShadow = submission?.anomaly_shadow ?? null
  const client = new FastApiClient()

  const downloadAttachment = async (file: SubmissionAttachment) => {
    if (!submission || !file.attachment_id) return
    const result = await client.downloadSubmissionAttachment(
      submission.submission_id,
      file.attachment_id,
      file.name,
      props.authToken,
    )
    triggerBlobDownload(result.blob, result.filename)
  }

  return (
    <Dialog
      open={Boolean(submission)}
      onOpenChange={(open) => (!open ? props.onClose() : undefined)}
    >
      <DialogContent className="max-h-[92vh] w-[calc(100vw-2rem)] max-w-[calc(100vw-2rem)] overflow-y-auto sm:max-w-5xl xl:max-w-6xl">
        {submission ? (
          <>
            <DialogHeader>
              <div className="flex items-start justify-between gap-3">
                <DialogTitle className="text-lg">
                  {submission.applicant_name || 'Candidat'}
                </DialogTitle>
                <div className="flex items-center gap-2">
                  <StatusBadge
                    tone={completenessTone[submission.completeness_status] ?? 'neutral'}
                  >
                    {submission.completeness_status}
                  </StatusBadge>
                  <StatusBadge tone={riskTone[submission.risk_level ?? 'low'] ?? 'neutral'}>
                    risque {submission.risk_level ?? 'low'}
                  </StatusBadge>
                </div>
              </div>
              <DialogDescription className="text-pretty">
                Dossier de candidature structure, screening de completude et de risque.
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-5">
              {/* Owner decision bar: review / accept / refuse, final states terminal. */}
              <div className="border-border bg-background/50 flex flex-wrap items-center justify-between gap-3 rounded-xl border p-3">
                <StatusBadge
                  tone={
                    submission.status === 'acceptee'
                      ? 'success'
                      : submission.status === 'refusee'
                        ? 'neutral'
                        : 'accent'
                  }
                >
                  {OWNER_STATUS_LABELS[submission.status] ?? submission.status}
                </StatusBadge>
                {props.onDecide && DECIDABLE_STATUSES.has(submission.status) ? (
                  <div className="flex flex-wrap gap-2">
                    {submission.status === 'received' ? (
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => props.onDecide?.(submission, 'en_revue')}
                      >
                        Passer en revue
                      </Button>
                    ) : null}
                    <Button
                      size="sm"
                      onClick={() => props.onDecide?.(submission, 'acceptee')}
                    >
                      Accepter
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => props.onDecide?.(submission, 'refusee')}
                    >
                      Refuser
                    </Button>
                  </div>
                ) : null}
              </div>

              {props.pending ? (
                <p className="text-muted-foreground text-xs">
                  Actualisation du screening et des facteurs SHAP...
                </p>
              ) : null}
              {props.error ? (
                <p className="border-border bg-muted/30 rounded-lg border px-3 py-2 text-xs">
                  {props.error}
                </p>
              ) : null}

              <AnomalyShadowPanel signal={anomalyShadow} />

              {submission.applicant_enterprise_id ? (
                <Button asChild variant="outline" size="sm">
                  <Link
                    to={`/entreprise/${encodeURIComponent(submission.applicant_enterprise_id)}`}
                  >
                    <Building2 className="size-4" />
                    Voir l'entreprise candidate
                  </Link>
                </Button>
              ) : null}

              <section>
                <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                  Motivation
                </h3>
                <p className="text-sm leading-relaxed">
                  {submission.motivation || 'Non renseignee.'}
                </p>
              </section>

              <DefinitionList
                items={[
                  { label: 'Budget / proposition', value: submission.proposed_budget_text || '-' },
                  { label: 'Statut', value: submission.status },
                  {
                    label: 'Score de risque',
                    value:
                      typeof submission.risk_score === 'number'
                        ? submission.risk_score.toFixed(2)
                        : '-',
                  },
                ]}
              />

              {referencesText ? (
                <section>
                  <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                    References / experiences
                  </h3>
                  <p className="text-sm leading-relaxed">{referencesText}</p>
                </section>
              ) : null}

              {certifications.length ? (
                <section>
                  <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                    Certifications declarees
                  </h3>
                  <div className="flex flex-wrap gap-1.5">
                    {certifications.map((cert) => (
                      <Badge key={cert} variant="secondary">
                        {cert}
                      </Badge>
                    ))}
                  </div>
                </section>
              ) : null}

              {contactName || contactEmail || contactPhone ? (
                <section>
                  <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                    Contact
                  </h3>
                  <div className="space-y-1 text-sm">
                    {contactName ? (
                      <p className="flex items-center gap-2">
                        <Building2 className="text-muted-foreground size-4" />
                        {contactName}
                      </p>
                    ) : null}
                    {contactEmail ? (
                      <p className="flex items-center gap-2">
                        <Mail className="text-muted-foreground size-4" />
                        <a className="hover:underline" href={`mailto:${contactEmail}`}>
                          {contactEmail}
                        </a>
                      </p>
                    ) : null}
                    {contactPhone ? (
                      <p className="flex items-center gap-2">
                        <Phone className="text-muted-foreground size-4" />
                        {contactPhone}
                      </p>
                    ) : null}
                  </div>
                </section>
              ) : null}

              <section>
                <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                  Jeu de preuves declare
                </h3>
                {attachments.length ? (
                  <ul className="space-y-1.5">
                    {attachments.map((file) => (
                      <li
                        key={`${file.category}-${file.name}`}
                        className="border-border bg-background/40 flex items-center gap-2 rounded-lg border px-3 py-2 text-sm"
                      >
                        <Paperclip className="text-muted-foreground size-4" />
                        <span className="min-w-0 flex-1 truncate">{file.name}</span>
                        <Badge variant="secondary" className="ml-auto normal-case">
                          {file.category}
                        </Badge>
                        {file.attachment_id ? (
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => void downloadAttachment(file)}
                          >
                            <Download className="size-3.5" />
                            Telecharger
                          </Button>
                        ) : (
                          <span className="text-muted-foreground text-xs">
                            non stocke
                          </span>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-muted-foreground text-sm">
                    Aucun document justificatif joint.
                  </p>
                )}
              </section>

              {missing.length || riskFlags.length ? (
                <section className="border-border grid gap-3 border-t pt-4 sm:grid-cols-2">
                  {missing.length ? (
                    <div>
                      <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                        Elements manquants
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {missing.map((item) => (
                          <Badge key={item} variant="warning">
                            {item}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  ) : null}
                  {riskFlags.length ? (
                    <div>
                      <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                        Signaux de risque
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {riskFlags.map((flag) => (
                          <Badge key={flag} variant="destructive">
                            {flag}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </section>
              ) : null}
            </div>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  )
}

function AnomalyShadowPanel(props: { signal: SubmissionAnomalyShadow | null }) {
  const signal = props.signal
  if (!signal || signal.status === 'disabled') return null

  if (signal.status !== 'scored') {
    return (
      <section className="border-border bg-muted/25 rounded-xl border p-4">
        <div className="flex items-center gap-2">
          <ScanSearch className="text-muted-foreground size-4" />
          <p className="text-sm font-medium">Signal statistique indisponible</p>
          <Badge variant="secondary">Shadow mode</Badge>
        </div>
        <p className="text-muted-foreground mt-2 text-xs leading-relaxed">
          Le screening deterministe reste actif. Aucune decision n'est affectee.
        </p>
      </section>
    )
  }

  const percentage = Math.max(0, Math.min(100, signal.calibrated_percentage ?? 0))
  const threshold = signal.global_threshold_percentage ?? 0
  const flagged = Boolean(signal.flagged_for_review)
  const factors = signal.top_factors ?? []
  const difference = percentage - threshold
  const distance = Math.abs(difference)

  return (
    <section
      className={`rounded-2xl border p-5 ${
        flagged
          ? 'border-amber-300/70 bg-amber-50/60 dark:border-amber-700/60 dark:bg-amber-950/15'
          : 'border-emerald-300/60 bg-emerald-50/50 dark:border-emerald-800/60 dark:bg-emerald-950/10'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <ScanSearch className="text-primary size-4" />
            <h3 className="text-sm font-semibold">Signal statistique experimental</h3>
            <Badge variant="secondary">Shadow mode</Badge>
          </div>
          <p className="text-muted-foreground mt-1 max-w-2xl text-xs leading-relaxed">
            Comparaison statistique avec les dossiers synthetiques du benchmark. Ce signal
            n'est ni une probabilite de fraude, ni une decision automatique.
          </p>
        </div>
      </div>

      <div className="mt-4 grid gap-2 sm:grid-cols-3">
        <div className="border-border/70 bg-background/70 rounded-xl border p-3">
          <p className="text-muted-foreground text-[0.68rem] font-medium uppercase">
            Signal du dossier
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
            {percentage.toFixed(1)}%
          </p>
        </div>
        <div className="border-border/70 bg-background/70 rounded-xl border p-3">
          <p className="text-muted-foreground text-[0.68rem] font-medium uppercase">
            Seuil de revue
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
            {threshold.toFixed(1)}%
          </p>
        </div>
        <div className="border-border/70 bg-background/70 rounded-xl border p-3">
          <p className="text-muted-foreground text-[0.68rem] font-medium uppercase">
            Ecart au seuil
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
            {difference >= 0 ? '+' : ''}{difference.toFixed(1)} pt
          </p>
        </div>
      </div>

      <div className="bg-muted relative mt-4 h-3 overflow-visible rounded-full">
        <div
          className={`h-full rounded-full ${flagged ? 'bg-amber-500' : 'bg-emerald-500'}`}
          style={{ width: `${percentage}%` }}
        />
        <div
          className="bg-foreground/70 absolute top-[-0.2rem] h-5 w-px"
          style={{ left: `${Math.max(0, Math.min(100, threshold))}%` }}
          title={`Seuil ${threshold.toFixed(1)}%`}
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        <StatusBadge tone={flagged ? 'warning' : 'success'}>
          {flagged ? 'Revue humaine suggeree' : 'Sous le seuil experimental'}
        </StatusBadge>
        <span className="text-muted-foreground text-xs">
          Aucun effet automatique sur le statut ou la decision
        </span>
      </div>

      <p className="border-border/70 bg-background/60 mt-3 rounded-lg border px-3 py-2 text-xs leading-relaxed">
        {flagged
          ? `Le signal depasse le seuil de ${distance.toFixed(1)} point(s). Une revue humaine est suggeree, sans presumer d'une fraude.`
          : `Le signal reste ${distance.toFixed(1)} point(s) sous le seuil. Le dossier n'est pas signale par le modele, sans garantie qu'il soit exempt d'anomalie.`}
      </p>

      {factors.length ? (
        <div className="border-border/70 mt-4 border-t pt-3">
          <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
            Principaux facteurs explicatifs SHAP
          </p>
          <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
            SHAP explique ce calcul local. Un facteur peut pousser le signal vers l'anomalie
            ou l'en eloigner, mais ne constitue jamais une preuve de fraude.
          </p>
          <div className="mt-2 grid gap-2 sm:grid-cols-3">
            {factors.map((factor) => (
              <div
                key={`${factor.rank}-${factor.factor}`}
                className="border-border/70 bg-background/70 rounded-lg border px-3 py-2"
              >
                <p className="text-xs font-medium leading-snug">{factor.label}</p>
                <p className="text-muted-foreground mt-1 text-[0.68rem]">
                  {factor.effect === 'augmente_le_signal_d_anomalie'
                    ? 'Augmente le signal'
                    : 'Reduit le signal'}
                </p>
                <div className="text-muted-foreground mt-2 flex flex-wrap justify-between gap-2 font-mono text-[0.65rem]">
                  <span>valeur {factor.observed_value.toFixed(3)}</span>
                  <span>
                    SHAP {factor.shap_contribution_to_anomaly_signal >= 0 ? '+' : ''}
                    {factor.shap_contribution_to_anomaly_signal.toFixed(4)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="border-border/70 mt-4 border-t pt-3">
          <p className="text-muted-foreground text-xs leading-relaxed">
            Les facteurs SHAP ne sont pas encore enregistres pour ce calcul. Redemarrez le
            backend puis rouvrez ce dossier pour lancer son explication actualisee.
          </p>
        </div>
      )}
    </section>
  )
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(url)
}
