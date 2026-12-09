# Instrucciones para agentes

## Identidad de git

- Los commits se hacen **siempre con la identidad del usuario**, nunca con la del modelo o agente (`Claude <noreply@anthropic.com>` u otra).
- Identidad: `Emmanuel Norambuena <eanorambuena@uc.cl>` (la misma de los commits existentes), como **autor y committer**.
- Antes del primer commit en un entorno nuevo, configurarla en el repo:

  ```bash
  git config user.name "Emmanuel Norambuena"
  git config user.email "eanorambuena@uc.cl"
  ```

- Verificar con `git log --format='%an <%ae> | %cn <%ce>' -1` después de commitear.
