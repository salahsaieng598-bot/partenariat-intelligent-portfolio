import type { ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'

import {
  MetricStrip,
  PageHeader,
  SectionCard,
  StatusBadge,
  WorkflowRail,
} from '@/components/shared'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type {
  AdvisoryWorkspaceState,
  HealthResponse,
  OperationalWorkspaceState,
} from '@/types/api'

export function TechnicalPage(props: {
  health: HealthResponse | null
  healthPending: boolean
  healthError: string | null
  advisory: AdvisoryWorkspaceState
  operational: OperationalWorkspaceState
  onRefreshHealth: () => Promise<void>
}) {
  return (
    <div className="space-y-4">
      <PageHeader
        aside={<StatusBadge tone="neutral">Diagnostic</StatusBadge>}
        description="Vue de debug pour l'encadrement et la validation des contrats backend. Elle reste optionnelle dans la demo mais utile pour verifier les payloads."
        eyebrow="Technique"
        highlights={[
          { label: 'Usage', value: 'Debug demo' },
          { label: 'Focus', value: 'Payloads et sante' },
          { label: 'Valeur', value: 'Tracabilite' },
        ]}
        signal="Cette page reste volontairement brute: elle expose les etats applicatifs sans les enjoliver."
        title="Observabilite locale"
      />

      <MetricStrip
        items={[
          { label: 'Health', value: props.health?.status ?? 'n/a' },
          { label: 'Modele', value: props.health?.model ?? '-' },
          { label: 'Tours conseil', value: props.advisory.history.length },
          { label: 'Tours offre', value: props.operational.history.length },
        ]}
      />

      <WorkflowRail
        caption="La lecture technique suit une logique simple: verifier la sante, puis observer advisory, operational et sorties aval."
        steps={[
          {
            label: 'Health',
            caption: 'Verifier le backend dialogue-service',
            state: 'active',
          },
          {
            label: 'Conseil',
            caption: 'Relire la derniere reponse advisory',
            state: 'upcoming',
          },
          {
            label: 'Offre',
            caption: 'Inspecter etat et session operationnels',
            state: 'upcoming',
          },
          {
            label: 'Aval',
            caption: 'Controler matching et documents',
            state: 'upcoming',
          },
        ]}
        title="Fil de controle"
      />

      <SectionCard
        title="Sante du backend"
        subtitle="Etat du FastAPI dialogue-service."
        actions={
          <Button
            variant="outline"
            size="sm"
            disabled={props.healthPending}
            onClick={() => {
              void props.onRefreshHealth()
            }}
          >
            <RefreshCw
              className={cn('size-4', props.healthPending && 'animate-spin')}
            />
            Rafraichir
          </Button>
        }
      >
        <JsonPanel
          value={{ health: props.health, error: props.healthError }}
        />
      </SectionCard>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard
          title="Dernier advisory payload"
          subtitle="Conversation et reponse conseil."
        >
          <JsonPanel
            value={{
              sessionId: props.advisory.sessionId,
              latestResponse: props.advisory.latestResponse,
              history: props.advisory.history,
            }}
          />
        </SectionCard>

        <SectionCard
          title="Dernier operational payload"
          subtitle="Etat de session, matching et documents."
        >
          <JsonPanel
            value={{
              sessionId: props.operational.sessionId,
              offreId: props.operational.offreId,
              latestResponse: props.operational.latestResponse,
              matching: props.operational.lastMatchingResult,
              documents: props.operational.lastDocgenResult,
            }}
          />
        </SectionCard>
      </div>
    </div>
  )
}

function JsonPanel(props: { value: unknown }): ReactNode {
  return (
    <pre className="border-border bg-secondary text-secondary-foreground max-h-[28rem] overflow-auto rounded-lg border p-4 font-mono text-xs leading-relaxed whitespace-pre-wrap">
      {JSON.stringify(props.value, null, 2)}
    </pre>
  )
}
