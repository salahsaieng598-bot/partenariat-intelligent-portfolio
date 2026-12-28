import { MessageSquare, ScrollText } from 'lucide-react'

import { OperationalForm } from '@/components/OperationalForm'
import {
  DefinitionList,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { Button } from '@/components/ui/button'
import type {
  OperationalFormValues,
  OperationalWorkspaceState,
} from '@/types/api'

export function OperationalPage(props: {
  state: OperationalWorkspaceState
  pending: boolean
  error: string | null
  onFormChange: (patch: Partial<OperationalFormValues>) => void
  onFormSubmit: (values: OperationalFormValues) => Promise<void>
  onResetSession: () => Promise<void>
  onOpenChat: () => void
  onStartNewOffer: () => void
}) {
  const latest = props.state.latestResponse
  const dialogueState = latest?.offre_json?.dialogue_state ?? {}
  const messageCount = props.state.history.length
  const hasBoundOffer = Boolean(props.state.offreId)

  const missingCount = latest?.champs_manquants?.length ?? 0

  return (
    <div className="space-y-5">
      <PageHeader
        aside={
          <>
            <StatusBadge tone="accent">Operationnel</StatusBadge>
            <StatusBadge tone="neutral">{latest?.state ?? 'init'}</StatusBadge>
          </>
        }
        description="Pilotez la structuration, la revue et le declenchement des workflows depuis la conversation. Les artefacts (matching, documents) se consultent dans leurs espaces dedies."
        eyebrow="Assistant Offre"
        title="Pilotage operationnel de l'offre"
      />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.55fr)_minmax(330px,0.85fr)]">
        <SectionCard
          title="Conversation operationnelle"
          subtitle="La conversation s'ouvre dans le panneau lateral partage, en mode operationnel."
        >
          <div className="flex flex-col items-start gap-4">
            <div className="bg-primary/10 text-primary flex size-11 items-center justify-center rounded-xl">
              <ScrollText className="size-6" />
            </div>
            <p className="text-muted-foreground max-w-prose text-sm leading-relaxed">
              Pilotez la structuration et le declenchement des workflows dans le fil
              operationnel. Une offre garde un seul fil de conversation.
            </p>
            {hasBoundOffer ? (
              <p className="text-warning border-warning/30 bg-warning/10 rounded-lg border px-3 py-2 text-sm">
                Vous etes actuellement lie a une offre existante. Utilisez
                <span className="font-semibold"> Nouvelle offre </span>
                pour demarrer un nouveau brouillon sans modifier l'offre precedente.
              </p>
            ) : null}
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" onClick={props.onStartNewOffer}>
                Nouvelle offre
              </Button>
              <Button onClick={props.onOpenChat}>
                <MessageSquare className="size-4" />
                {messageCount > 0 ? 'Reprendre la conversation' : 'Ouvrir la conversation'}
              </Button>
            </div>
            {messageCount > 0 ? (
              <p className="text-muted-foreground text-xs">
                {messageCount} message(s) dans le fil operationnel.
              </p>
            ) : null}
          </div>
        </SectionCard>

        <aside className="flex flex-col gap-4">
          <SectionCard
            tone="accent"
            title="Controle de workflow"
            subtitle="Signaux renvoyes par le backend en direct."
            actions={
              <Button
                variant="outline"
                size="sm"
                disabled={props.pending}
                onClick={() => {
                  void props.onResetSession()
                }}
              >
                Reinitialiser
              </Button>
            }
          >
            <div className="mb-4 flex flex-wrap gap-2">
              <SignalChip
                tone={missingCount === 0 ? 'success' : 'warning'}
                label={`${missingCount} champ(s) manquant(s)`}
              />
              <SignalChip
                tone={latest?.should_call_matching ? 'accent' : 'muted'}
                label={latest?.should_call_matching ? 'Matching pret' : 'Matching en attente'}
              />
              <SignalChip
                tone={latest?.should_call_docgen ? 'accent' : 'muted'}
                label={latest?.should_call_docgen ? 'Document pret' : 'Document en attente'}
              />
            </div>
            <DefinitionList
              items={[
                { label: 'Etat', value: latest?.state ?? 'init' },
                {
                  label: 'Alerte NLI',
                  value: latest?.validation_nli?.alerte ? 'Oui' : 'Non',
                },
                {
                  label: 'NDA detecte',
                  value: latest?.signaux_contractuels?.nda_required
                    ? 'Oui'
                    : 'Non',
                },
                {
                  label: 'Session',
                  value: props.state.sessionId.slice(0, 8),
                },
              ]}
            />
            {latest?.alerts?.length ? (
              <div className="mt-4 space-y-2">
                {latest.alerts.map((alert) => (
                  <p
                    key={alert}
                    className="text-warning border-warning/30 bg-warning/10 rounded-md border px-3 py-2 text-sm"
                  >
                    {alert}
                  </p>
                ))}
              </div>
            ) : null}
          </SectionCard>

          <SectionCard
            title="Synthese de l'offre"
            subtitle="Le contexte structure reste separe du transcript."
          >
            <DefinitionList
              items={[
                {
                  label: 'Organisation',
                  value: readDialogueSlot(dialogueState, 'org_name') || '-',
                },
                {
                  label: 'Secteur',
                  value:
                    readDialogueSlot(dialogueState, 'secteur_activite') || '-',
                },
                {
                  label: 'Partenaire recherche',
                  value:
                    readDialogueSlot(
                      dialogueState,
                      'type_partenaire_recherche',
                    ) || '-',
                },
                {
                  label: 'Zone cible',
                  value: readDialogueSlot(dialogueState, 'zone_cible') || '-',
                },
                {
                  label: 'Budget',
                  value:
                    readDialogueSlot(dialogueState, 'budget_partenariat_mad') ||
                    '-',
                },
                {
                  label: 'Duree',
                  value:
                    readDialogueSlot(dialogueState, 'duree_partenariat') || '-',
                },
              ]}
            />
            {latest?.review_summary ? (
              <div className="border-border bg-background/40 mt-4 rounded-lg border p-4">
                <h3 className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
                  Resume de revue
                </h3>
                <p className="text-sm leading-relaxed">{latest.review_summary}</p>
              </div>
            ) : null}
          </SectionCard>
        </aside>
      </div>

      <OperationalForm
        onChange={props.onFormChange}
        onSubmit={props.onFormSubmit}
        pending={props.pending}
        values={props.state.formDraft}
      />
    </div>
  )
}

function readDialogueSlot(
  dialogueState: Record<string, { value?: string | string[] | null }>,
  key: string,
): string {
  const rawValue = dialogueState[key]?.value
  if (Array.isArray(rawValue)) {
    return rawValue.filter(Boolean).join(', ')
  }
  return typeof rawValue === 'string' ? rawValue : ''
}
