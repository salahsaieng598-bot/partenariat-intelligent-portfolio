import { useCallback, useEffect, useMemo, useState } from 'react'
import { History, MapPin, Layers, Target } from 'lucide-react'

import { MatchingWorkspace } from '@/components/MatchingWorkspace'
import {
  EmptyState,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { FastApiClient } from '@/lib/api'
import type {
  BusinessOffer,
  MatchingResult,
  MatchingRunDetail,
  MatchingRunSummary,
} from '@/types/api'

/** Adapt a persisted matching run into the live MatchingResult shape, so live and
 *  reopened runs render through the same candidate UI. */
function runToResult(run: MatchingRunDetail): MatchingResult {
  return {
    offre_id: run.offre_id,
    top_N: run.candidates.map((candidate) => {
      const payload = candidate.payload ?? {}
      return {
        profil_id: candidate.profil_id ?? '',
        org: candidate.org ?? undefined,
        rrf_score: candidate.rrf_score ?? undefined,
        rang_c1: candidate.rang_c1 ?? undefined,
        rang_c2: candidate.rang_c2 ?? undefined,
        rang_c4: candidate.rang_c4 ?? numberFromPayload(payload, 'rang_c4'),
        passed_c3: candidate.passed_c3 ?? undefined,
        score_c1_cosinus: candidate.score_c1_cosinus ?? undefined,
        score_c2_bm25: candidate.score_c2_bm25 ?? undefined,
        score_c4: candidate.score_c4 ?? numberFromPayload(payload, 'score_c4'),
        contributions:
          candidate.contributions ?? recordFromPayload(payload, 'contributions'),
        priority_matches:
          candidate.priority_matches ?? stringArrayFromPayload(payload, 'priority_matches'),
        c4_explanation:
          candidate.c4_explanation ?? c4ExplanationFromPayload(payload),
        bass_shadow:
          candidate.bass_shadow ?? bassShadowFromPayload(payload),
        raison_c3: candidate.raison_c3 ?? undefined,
      }
    }),
    nb_candidats_c1: run.nb_candidats_c1 ?? undefined,
    nb_candidats_c2: run.nb_candidats_c2 ?? undefined,
    nb_apres_filtres_c3: run.nb_apres_filtres_c3 ?? undefined,
    nb_final: run.nb_final ?? run.top_n_count,
    metadata: run.metadata,
  }
}

function numberFromPayload(
  payload: Record<string, unknown>,
  key: string,
): number | undefined {
  const value = payload[key]
  return typeof value === 'number' ? value : undefined
}

function recordFromPayload(
  payload: Record<string, unknown>,
  key: string,
): Record<string, number> | undefined {
  const value = payload[key]
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined
  }
  const entries = Object.entries(value).filter((entry): entry is [string, number] => {
    return typeof entry[1] === 'number'
  })
  return entries.length > 0 ? Object.fromEntries(entries) : undefined
}

function stringArrayFromPayload(
  payload: Record<string, unknown>,
  key: string,
): string[] | undefined {
  const value = payload[key]
  if (!Array.isArray(value)) {
    return undefined
  }
  const strings = value.filter((item): item is string => typeof item === 'string')
  return strings.length > 0 ? strings : undefined
}

function c4ExplanationFromPayload(
  payload: Record<string, unknown>,
): MatchingResult['top_N'][number]['c4_explanation'] {
  const value = payload.c4_explanation
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined
  }
  const explanation = value as Record<string, unknown>
  return {
    graph_support:
      typeof explanation.graph_support === 'number'
        ? explanation.graph_support
        : undefined,
    priority_matches: Array.isArray(explanation.priority_matches)
      ? explanation.priority_matches.filter(
          (item): item is string => typeof item === 'string',
        )
      : undefined,
  }
}

function bassShadowFromPayload(
  payload: Record<string, unknown>,
): MatchingResult['top_N'][number]['bass_shadow'] {
  const value = payload.bass_shadow
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined
  }
  return value as MatchingResult['top_N'][number]['bass_shadow']
}

export function MatchingPage(props: {
  result: MatchingResult | null
  matchingPayload: Record<string, unknown> | null
  offreId: string | null
  authToken: string | null
}) {
  const client = useMemo(() => new FastApiClient(), [])
  const [runs, setRuns] = useState<MatchingRunSummary[]>([])
  const [openRun, setOpenRun] = useState<MatchingRunDetail | null>(null)
  const [offer, setOffer] = useState<BusinessOffer | null>(null)
  const [pending, setPending] = useState(false)

  const reopen = useCallback(
    async (runId: string) => {
      if (!props.authToken) return
      try {
        setOpenRun(await client.getMatchingRun(runId, props.authToken))
      } catch {
        setOpenRun(null)
      }
    },
    [client, props.authToken],
  )

  // Bind everything to the current offer: its registry detail (recap) + its
  // persisted matching runs. Resets the reopened run when the offer changes.
  const loadOfferContext = useCallback(async () => {
    setOpenRun(null)
    if (!props.authToken || !props.offreId) {
      setRuns([])
      setOffer(null)
      return
    }
    setPending(true)
    try {
      setRuns(await client.listMatchingRuns(props.offreId, props.authToken))
    } catch {
      setRuns([])
    } finally {
      setPending(false)
    }
    try {
      setOffer(await client.getOfferDetail(props.offreId, props.authToken))
    } catch {
      setOffer(null)
    }
  }, [client, props.authToken, props.offreId])

  useEffect(() => {
    void loadOfferContext()
  }, [loadOfferContext])

  // Auto-open the latest run when there is no live result, so candidates show
  // immediately for a freshly opened offer (not just an empty history table).
  useEffect(() => {
    if (!props.result && !openRun && runs.length > 0) {
      void reopen(runs[0].run_id)
    }
  }, [props.result, openRun, runs, reopen])

  const activeResult = props.result ?? (openRun ? runToResult(openRun) : null)
  const activePayload = props.result
    ? props.matchingPayload
    : (openRun?.matching_payload ?? null)

  const offerTitle = offer?.title?.trim()
  const constraints = offer?.required_partner_certifications ?? []

  if (!props.offreId) {
    return (
      <div className="space-y-5">
        <PageHeader
          aside={<StatusBadge tone="accent">Aide a la decision</StatusBadge>}
          description="Le matching est desormais centre sur une offre. Ouvrez une offre pour afficher ses partenaires classes."
          eyebrow="Matching"
          title="Matching par offre"
        />
        <SectionCard title="Aucune offre active" subtitle="Le matching est lie a une offre.">
          <EmptyState
            icon={<Target className="size-6" />}
            title="Ouvrez une offre pour voir son matching"
            body="Depuis Mes offres, utilisez le bouton Matching d'une offre, ou lancez une recherche depuis l'Assistant Offre."
          />
        </SectionCard>
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <PageHeader
        aside={<StatusBadge tone="accent">Matching de cette offre</StatusBadge>}
        description="Le moteur repere les profils par recherche semantique et lexicale, applique les regles d'eligibilite, puis produit un classement RRF pour revue humaine."
        eyebrow="Matching"
        title={offerTitle ? `Matching - ${offerTitle}` : 'Matching de l\'offre'}
      />

      {/* Offer-centric recap so the page reads as "matching for THIS offer". */}
      <SectionCard
        title="Offre ciblee"
        subtitle="Contexte de l'offre pour laquelle ces partenaires sont classes."
      >
        {offer ? (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              {offer.source_sector ? (
                <SignalChip tone="accent" icon={<Layers />} label={offer.source_sector} />
              ) : null}
              {offer.target_zone ? (
                <SignalChip icon={<MapPin />} label={offer.target_zone} />
              ) : null}
              {offer.partner_type ? <SignalChip label={offer.partner_type} /> : null}
              {offer.partner_size_preference ? (
                <SignalChip label={`Taille: ${offer.partner_size_preference}`} />
              ) : null}
            </div>
            {offer.summary ? (
              <p className="text-muted-foreground text-sm leading-relaxed">{offer.summary}</p>
            ) : null}
            {constraints.length > 0 ? (
              <p className="text-sm">
                <span className="text-muted-foreground">Certifications requises : </span>
                {constraints.join(', ')}
              </p>
            ) : null}
          </div>
        ) : (
          <p className="text-muted-foreground text-sm">
            Contexte de l'offre indisponible (offre non persistee).
          </p>
        )}
      </SectionCard>

      <MatchingWorkspace matchingPayload={activePayload} result={activeResult} />

      <SectionCard
        title="Historique des recherches"
        subtitle="Chaque execution conserve son classement, ses explications et son avis BASS lorsqu'il est disponible."
      >
        {pending ? (
          <p className="text-muted-foreground text-sm">Chargement de l'historique...</p>
        ) : runs.length === 0 ? (
          <EmptyState
            icon={<History className="size-6" />}
            title="Pas encore d'historique"
            body="Les recherches lancees pour cette offre apparaitront ici et resteront reouvrables."
          />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Date</TableHead>
                <TableHead>Retenus</TableHead>
                <TableHead>Parcours C1 / C2 vers C3</TableHead>
                <TableHead className="text-right">Action</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {runs.map((run) => {
                const isActive = openRun?.run_id === run.run_id
                return (
                  <TableRow key={run.run_id} className={isActive ? 'bg-primary/[0.04]' : undefined}>
                    <TableCell className="font-mono text-xs">
                      {new Date(run.created_at).toLocaleString('fr-FR')}
                    </TableCell>
                    <TableCell className="tabular-nums">{run.nb_final ?? run.top_n_count}</TableCell>
                    <TableCell className="text-muted-foreground text-xs">
                      <span className="font-mono">
                        {run.nb_candidats_c1 ?? '-'} / {run.nb_candidats_c2 ?? '-'}
                      </span>{' '}
                      reperes
                      <span className="mx-1.5">→</span>
                      <span className="text-foreground font-mono font-semibold">
                        {run.nb_apres_filtres_c3 ?? '-'}
                      </span>{' '}
                      admissibles
                    </TableCell>
                    <TableCell className="text-right">
                      <Button
                        size="sm"
                        variant={isActive ? 'secondary' : 'outline'}
                        onClick={() => void reopen(run.run_id)}
                      >
                        {isActive ? 'Affichee' : 'Reouvrir'}
                      </Button>
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        )}
      </SectionCard>
    </div>
  )
}
