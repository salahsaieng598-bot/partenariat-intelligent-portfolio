import type { ChangeEvent, ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { SectionCard } from '@/components/shared'
import type { OperationalFormValues } from '@/types/api'

interface OperationalFormProps {
  values: OperationalFormValues
  pending: boolean
  onChange: (patch: Partial<OperationalFormValues>) => void
  onSubmit: (values: OperationalFormValues) => Promise<void> | void
}

export function OperationalForm(props: OperationalFormProps) {
  const handleTextChange =
    (field: keyof OperationalFormValues) =>
    (event: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      props.onChange({
        [field]: event.target.value,
      } as Partial<OperationalFormValues>)
    }

  const handleBooleanChange =
    (field: keyof OperationalFormValues) => (checked: boolean) => {
      props.onChange({ [field]: checked } as Partial<OperationalFormValues>)
    }

  return (
    <SectionCard
      title="Brief structure"
      subtitle="Le formulaire alimente la meme logique FastAPI que la conversation."
      actions={
        <Button
          disabled={props.pending}
          onClick={() => {
            void props.onSubmit(props.values)
          }}
        >
          Envoyer le brief
        </Button>
      }
    >
      <div className="grid gap-5 lg:grid-cols-2">
        <FieldGroup title="Votre entreprise">
          <LabeledInput
            label="Organisation"
            name="org"
            onChange={handleTextChange('org')}
            value={props.values.org}
          />
          <LabeledInput
            label="Secteur"
            name="secteur"
            onChange={handleTextChange('secteur')}
            value={props.values.secteur}
          />
          <LabeledInput
            label="Zone d'implantation"
            name="zone_implantation"
            onChange={handleTextChange('zone_implantation')}
            value={props.values.zone_implantation}
          />
          <LabeledInput
            label="Certifications"
            name="certif"
            onChange={handleTextChange('certif')}
            placeholder="ISO 9001, ISO 14001"
            value={props.values.certif}
          />
          <LabeledInput
            label="Effectif"
            name="taille_effectif"
            onChange={handleTextChange('taille_effectif')}
            value={props.values.taille_effectif}
          />
          <LabeledInput
            label="CA annuel (MAD)"
            name="chiffre_affaires_annuel_mad"
            onChange={handleTextChange('chiffre_affaires_annuel_mad')}
            value={props.values.chiffre_affaires_annuel_mad}
          />
        </FieldGroup>

        <FieldGroup title="Partenaire recherche">
          <LabeledInput
            label="Type de partenaire"
            name="partenaire"
            onChange={handleTextChange('partenaire')}
            value={props.values.partenaire}
          />
          <LabeledInput
            label="Zone cible"
            name="zone_cible"
            onChange={handleTextChange('zone_cible')}
            value={props.values.zone_cible}
          />
          <LabeledInput
            label="Exigences sectorielles"
            name="exigences_sectorielles"
            onChange={handleTextChange('exigences_sectorielles')}
            value={props.values.exigences_sectorielles}
          />
          <LabeledInput
            label="Certifications requises"
            name="certifications_requises"
            onChange={handleTextChange('certifications_requises')}
            placeholder="ISO 22000, CE marking"
            value={props.values.certifications_requises}
          />
          <LabeledInput
            label="Preference de taille"
            name="preference_taille_partenaire"
            onChange={handleTextChange('preference_taille_partenaire')}
            value={props.values.preference_taille_partenaire}
          />
        </FieldGroup>

        <div className="lg:col-span-2">
          <FieldGroup title="Conditions">
            <div className="grid gap-4 sm:grid-cols-2">
              <LabeledInput
                label="Budget ou montant"
                name="montant"
                onChange={handleTextChange('montant')}
                value={props.values.montant}
              />
              <LabeledInput
                label="Duree"
                name="duree"
                onChange={handleTextChange('duree')}
                value={props.values.duree}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="obligation">Obligations particulieres</Label>
              <Textarea
                id="obligation"
                name="obligation"
                onChange={handleTextChange('obligation')}
                rows={3}
                value={props.values.obligation}
              />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <ToggleRow
                checked={props.values.exclusivite}
                onCheckedChange={handleBooleanChange('exclusivite')}
                label="Exclusivite territoriale ou sectorielle"
              />
              <ToggleRow
                checked={props.values.confidentialite}
                onCheckedChange={handleBooleanChange('confidentialite')}
                label="Confidentialite / NDA a prevoir"
              />
            </div>
          </FieldGroup>
        </div>
      </div>
    </SectionCard>
  )
}

function FieldGroup(props: { title: string; children: ReactNode }) {
  return (
    <div className="border-border bg-background/40 space-y-4 rounded-lg border p-4">
      <h3 className="text-muted-foreground text-xs font-semibold tracking-wide uppercase">
        {props.title}
      </h3>
      {props.children}
    </div>
  )
}

function LabeledInput(props: {
  label: string
  name: string
  value: string
  onChange: (event: ChangeEvent<HTMLInputElement>) => void
  placeholder?: string
}) {
  return (
    <div className="space-y-2">
      <Label htmlFor={props.name}>{props.label}</Label>
      <Input
        id={props.name}
        name={props.name}
        onChange={props.onChange}
        placeholder={props.placeholder}
        value={props.value}
      />
    </div>
  )
}

function ToggleRow(props: {
  checked: boolean
  onCheckedChange: (checked: boolean) => void
  label: string
}) {
  return (
    <label className="border-border bg-card flex cursor-pointer items-center gap-3 rounded-lg border p-3 text-sm">
      <Switch checked={props.checked} onCheckedChange={props.onCheckedChange} />
      <span>{props.label}</span>
    </label>
  )
}
