# Struttura della repo GlassesRelay

**GlassesRelay** prende il video dalla fotocamera dei Ray-Ban Meta e lo rende visibile in diretta dal browser del laptop. Il telefono fa da ponte.

```
Ray-Ban Meta ──Bluetooth/Wi-Fi──▶ telefono Android (app) ──Wi-Fi/HTTP──▶ browser del laptop
                                   frame I420 → JPEG → server MJPEG :8080
```

## Albero dei file

```
GlassesRelay/
├── README.md                     istruzioni d'uso, endpoint, limiti, troubleshooting
├── laptop/
│   └── record.py                 registratore opzionale (Python, solo libreria standard)
└── android/                      progetto Android Studio
    ├── settings.gradle.kts       repository Maven e modulo :app
    ├── build.gradle.kts          dichiara i plugin, senza applicarli
    ├── gradle.properties         opzioni JVM/AndroidX
    ├── gradle/
    │   ├── libs.versions.toml    catalogo delle versioni delle dipendenze
    │   └── wrapper/              Gradle wrapper (jar + versione 8.14.1)
    ├── gradlew, gradlew.bat      script del wrapper per Linux/macOS e Windows
    ├── .gitignore
    └── app/
        ├── build.gradle.kts      configurazione del modulo app
        └── src/main/
            ├── AndroidManifest.xml
            ├── res/values/themes.xml
            └── java/com/example/glassesrelay/
                ├── MainActivity.kt     interfaccia (Compose) e permessi
                ├── RelayEngine.kt      logica: occhiali → frame → server (vive quanto il processo)
                ├── RelayService.kt     foreground service: tiene vivo lo stream fuori dall'app
                ├── JpegEncoder.kt      conversione I420 → JPEG
                └── MjpegServer.kt      server HTTP fatto a mano
```

Ci sono due programmi indipendenti: l'**app Android**, che fa tutto il lavoro, e **record.py**, facoltativo. Sul laptop per guardare basta il browser.

---

## 1. Configurazione di build (Gradle)

**[settings.gradle.kts](android/settings.gradle.kts)**
- Indica dove scaricare i plugin: Google, Maven Central e Gradle Plugin Portal.
- Indica dove scaricare le librerie: Google e Maven Central. L'SDK Meta (`com.meta.wearable`) è su Maven Central e si scarica senza token.
- `FAIL_ON_PROJECT_REPOS` vieta ai singoli moduli di aggiungere altri repository.
- Include un solo modulo, `:app`.

**[build.gradle.kts](android/build.gradle.kts)** (radice): dichiara i tre plugin (Android application, Kotlin, compilatore Compose) con `apply false`. Li rende disponibili, ma ad applicarli è il modulo app.

**[libs.versions.toml](android/gradle/libs.versions.toml)** è il "version catalog", cioè tutte le versioni in un unico punto:
- AGP 8.11.1, Kotlin 2.2.21, Compose BOM 2026.05.01, lifecycle 2.10.0
- **`mwdat = "1.0.1"`**: il *Meta Wearables Device Access Toolkit*, diviso in `mwdat-core` (registrazione, dispositivi, sessioni, permessi) e `mwdat-camera` (stream video).

**[app/build.gradle.kts](android/app/build.gradle.kts)**
- `minSdk 31` (Android 12), `targetSdk/compileSdk 36`, Java/Kotlin 17, Compose attivo.
- Legge `local.properties` e inietta nel manifest `mwdat_application_id` e `mwdat_client_token`, con valore predefinito `"0"`. In Developer Mode di Meta AI lo zero va bene. Per distribuire l'app servirebbero valori veri presi dal Wearables Developer Center.
- Dipendenze: activity-compose, material3, lifecycle (runtime e viewmodel per Compose), mwdat-core, mwdat-camera.

**gradlew / gradlew.bat / wrapper/**: file standard generati. Scaricano e usano Gradle 8.14.1 senza bisogno di installarlo. Non si toccano.

**[.gitignore](android/.gitignore)**: la regola `/build` copre solo `android/build/` e non `android/app/build/`.

---

## 2. [AndroidManifest.xml](android/app/src/main/AndroidManifest.xml)

- **Permessi**: `BLUETOOTH`, `BLUETOOTH_CONNECT` per parlare con gli occhiali, `INTERNET` e `ACCESS_NETWORK_STATE` per il server.
- **meta-data** letti dall'SDK Meta: Application ID, Client Token e `ANALYTICS_OPT_OUT=true`, che disattiva la telemetria Meta.
- **Una sola Activity**, `MainActivity`, con due intent-filter:
  - `MAIN/LAUNCHER`: l'icona nel launcher
  - un deep link con schema `glassesrelay://`. Serve all'**app Meta AI** per riportarti nell'app dopo la registrazione o la concessione dei permessi.
- `singleTop` evita che il deep link apra una seconda copia dell'Activity. `portrait` blocca l'orientamento.
- Un **service** `RelayService` di tipo `connectedDevice`, non esportato: tiene vivo il processo mentre lo stream gira in background. Richiede i permessi `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_CONNECTED_DEVICE`, `WAKE_LOCK` e `POST_NOTIFICATIONS` (quest'ultimo serve solo a mostrare la notifica).

**[themes.xml](android/app/src/main/res/values/themes.xml)**: tema Material senza action bar e con sfondo nero. Evita un flash bianco all'avvio, poi il resto lo disegna Compose.

---

## 3. Codice Kotlin: i quattro file

### [MainActivity.kt](android/app/src/main/java/com/example/glassesrelay/MainActivity.kt): interfaccia e permessi

Gestisce i permessi in due livelli:

1. **Permessi Android** (`androidPermissions`). A ogni `onStart()` chiede BLUETOOTH, BLUETOOTH_CONNECT e INTERNET. Se vengono concessi, chiama **`Wearables.initialize(this)`** una sola volta (flag `sdkInitialized`) e poi `vm.onSdkReady()`.
2. **Permesso fotocamera degli occhiali** (`wearablesPermission`). Non è un permesso Android: lo concede l'**app Meta AI**, tramite `Wearables.RequestPermissionContract()`. Il codice trasforma questo meccanismo a callback in una funzione `suspend`:
   - `requestWearablesPermission()` crea una `suspendCancellableCoroutine` e salva la continuation
   - quando arriva il risultato, la callback la riprende con `resume(...)`
   - un `Mutex` impedisce due richieste contemporanee

   In questo modo `RelayEngine` può semplicemente scrivere `status = requestPermission(Permission.CAMERA)`.

In `onCreate`:
- `FLAG_KEEP_SCREEN_ON` tiene acceso lo schermo mentre l'app è in primo piano
- `setContent { RelayScreen(...) }` usa un tema scuro

La composable **`RelayScreen`**, dall'alto in basso:
- titolo
- **URL da aprire sul laptop** (`http://<ip>:8080`), oppure un avviso se il telefono non ha rete
- **stato**: registrazione, occhiali trovati, sessione/stream. Diventa rosso quando è "live".
- **errore**, con pulsante OK che chiama `clearError`
- **anteprima** del video, oppure "No video"
- **pulsante principale**, a seconda dello stato:
  - non registrato: *Connect to Meta AI*
  - fermo: *Start streaming* (*Starting…* mentre è `busy`)
  - attivo: *Stop* (rosso)
- **selettori**: risoluzione (LOW/MEDIUM/HIGH = 360×640, 504×896, 720×1280), fps (7/15/24/30) e qualità JPEG. Si possono cambiare solo da fermo.
- statistiche: fps reali, spettatori, risoluzione
- *Disconnect app from Meta AI*, per annullare la registrazione

Lo stato arriva da `RelayEngine` (preso con `RelayEngine.get(application)`) tramite `collectAsStateWithLifecycle()`. L'Activity non contiene logica, solo presentazione.

### [RelayEngine.kt](android/app/src/main/java/com/example/glassesrelay/RelayEngine.kt): il cuore dell'app

È un singleton (`RelayEngine.get(app)`) con un proprio `CoroutineScope`: non dipende dall'Activity, quindi chiudere la schermata non ferma lo stream. Avvia `RelayService` quando premi Start (va fatto con l'app in primo piano, Android lo vieta dal background) e lo ferma in `teardown()` o se l'avvio fallisce.

**`RelayUi`** è una data class immutabile con tutto lo stato mostrato a schermo: registrazione, numero di occhiali, stato di sessione e stream, impostazioni, URL, fps, spettatori, errore. Ha due proprietà derivate, `isRegistered` e `isActive`. Viene esposta come `StateFlow` e si aggiorna con `_ui.update { it.copy(...) }`.

Gli altri campi:
- `preview`: un `StateFlow<ImageBitmap?>` separato per l'anteprima
- `server`: un `MjpegServer(8080)`
- `encoder`, `encodeThread` (un singolo thread) e il flag `encoding`
- `session`, `camera`, `stream`, cioè gli oggetti dell'SDK Meta, e `jobs`, le coroutine da cancellare allo stop

**`init`**:
- avvia subito il server HTTP, che è attivo anche senza stream
- lancia un ciclo che ogni secondo aggiorna URL (gli IP possono cambiare), fps e spettatori

**`onSdkReady()`** si iscrive a due flow dell'SDK:
- `Wearables.registrationState`
- `Wearables.devices`, per sapere quanti occhiali sono visibili

**`register` / `unregister`**: delegano all'SDK, che apre l'app Meta AI.

**`start()`**, la catena di avvio:
1. controlla il permesso fotocamera con `checkPermissionStatus` e, se manca, lo richiede
2. **`openSession()`**: `Wearables.createSession(AutoDeviceSelector())`, che sceglie gli occhiali da solo
   - si iscrive a `errors` e a `state` **prima** di chiamare `s.start()`, così non perde eventi
   - quando lo stato passa a `STARTED`, esegue `addCamera`
   - quando passa a `STOPPED`, esegue `teardown()`
3. **`addCamera()`**: `s.addCamera(StreamConfiguration(quality, fps))`, poi si iscrive a:
   - `videoStream`, i frame, sul dispatcher `Default`, dove chiama `onFrame`
   - `state`: aggiorna `server.streaming` e l'interfaccia
   - `errorStream`

   Infine chiama `st.start()`.

**`onFrame()`** è la parte più delicata per le prestazioni:
- scarta i frame compressi; si aspetta I420 grezzo
- **frame dropping**: se l'encoder sta ancora lavorando sul frame precedente (`compareAndSet` fallisce), il frame nuovo viene scartato. Meglio perdere frame che accumulare ritardo.
- **copia subito** il buffer, perché l'SDK potrebbe riutilizzarlo appena la funzione ritorna
- sul thread di encoding:
  - comprime in JPEG
  - `server.publish(...)` con il timestamp degli occhiali (`presentationTimeUs`)
  - aggiorna l'anteprima a schermo solo 1 frame su 3, a metà risoluzione (`inSampleSize=2`), e solo se la schermata è visibile (`subscriptionCount > 0`), per risparmiare CPU

**`stop()`** ferma la camera e la sessione. Lo stato `STOPPED` che ne segue fa partire `teardown()`, che cancella i job, azzera i riferimenti e resetta l'interfaccia.

Server e thread non vengono mai chiusi esplicitamente: muoiono con il processo.

### [RelayService.kt](android/app/src/main/java/com/example/glassesrelay/RelayService.kt): stream in background

Non fa lavoro: esiste perché Android non uccida il processo quando esci dall'app.
- `startForeground(..., FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)` con una notifica che mostra l'URL, si apre l'app toccandola e ha un pulsante **Stop**
- prende un **wake lock** parziale (la CPU non dorme a schermo spento) e un **Wi-Fi lock**
- `START_NOT_STICKY`: se il sistema lo uccide comunque non riparte, perché la sessione con gli occhiali è persa

### [JpegEncoder.kt](android/app/src/main/java/com/example/glassesrelay/JpegEncoder.kt): da I420 a JPEG

Gli occhiali, tramite l'SDK, consegnano frame in formato **I420**: prima il piano Y (luminanza), poi un piano U grande un quarto, poi un piano V grande un quarto. L'encoder JPEG di Android (`YuvImage`) accetta solo **NV21**: piano Y, poi V e U alternati. Quindi:
- `copyI420()` copia i byte dal `ByteBuffer` dell'SDK, controllando le dimensioni
- `encode()` copia Y così com'è, poi ricompone la crominanza come VUVUVU…, e infine `compressToJpeg`
- l'array NV21 e il `ByteArrayOutputStream` vengono riutilizzati per non allocare memoria a ogni frame

### [MjpegServer.kt](android/app/src/main/java/com/example/glassesrelay/MjpegServer.kt): server HTTP scritto a mano

È un server HTTP minimale su `ServerSocket`, senza librerie.

- **`publish()`** salva l'ultimo frame (`latest`) con un numero progressivo `seq`, registra il timestamp per calcolare gli fps e fa `notifyAll()` per svegliare i client in attesa.
- **`start()`**: un thread demone accetta le connessioni e le passa a un thread pool, un thread per client.
- **`handle()`** legge la riga della richiesta, salta gli header e smista in base al percorso:

  | Percorso | Risposta |
  |---|---|
  | `/` | pagina HTML di visualizzazione (`VIEWER_HTML`, scritta nel codice) |
  | `/stream` | **MJPEG**, cioè `multipart/x-mixed-replace`: una sequenza infinita di JPEG separati da un boundary, che i browser mostrano come video |
  | `/snapshot.jpg` | l'ultimo frame, oppure 503 se non ce n'è ancora uno |
  | `/status` | JSON con streaming, dimensioni, fps, frames, viewers |

- **`stream()`**: per ogni client un ciclo che aspetta un frame nuovo (`wait(1000)`) e lo invia con header personalizzati:
  - `X-Frame-Seq`
  - `X-Glasses-Pts-Us` (timestamp degli occhiali)
  - `X-Phone-Time-Ms`

  Tutti i client condividono lo stesso `latest`: un client lento salta frame invece di rallentare gli altri.
- **`localAddresses()`**: elenca gli IPv4 privati del telefono (Wi-Fi e hotspot). Sono gli URL mostrati nell'app.
- **Pagina viewer**: tema scuro, pallino rosso "live", pulsanti Rotate, Snapshot e Fullscreen, statistiche lette da `/status`.

---

## 4. [laptop/record.py](laptop/record.py): registratore opzionale

È uno script Python che usa solo la libreria standard.

- `frames(url)` è un parser MJPEG fatto a mano: legge il boundary dal Content-Type e per ogni parte restituisce header e byte del JPEG.
- `main()`:
  - argomenti: IP del telefono, `--port`, `--out`, `--seconds`, `--mp4`
  - crea la cartella `glasses_YYYYMMDD_HHMMSS/`
  - salva ogni frame come `frame_000001.jpg` e scrive in **`frames.csv`** cinque campi: file, seq, timestamp degli occhiali, ora del telefono, ora del laptop. Con tre orologi diversi si possono misurare latenza e frame persi.
  - se lo stream si interrompe **riprova ogni 2 secondi**
  - si ferma con Ctrl+C o dopo `--seconds`
- `build_mp4()`: se c'è ffmpeg, mette insieme i JPEG in un `.mp4` H.264 con l'fps medio misurato. Il filtro `pad` porta le dimensioni a numeri pari, come richiede yuv420p.

---

## 5. Il percorso completo di un frame

1. Il sensore degli occhiali cattura un frame, che viaggia via BT/Wi-Fi verso l'SDK Meta sul telefono.
2. `stream.videoStream` lo emette come `VideoFrame` in I420.
3. `RelayEngine.onFrame` copia il buffer, oppure lo scarta se l'encoder è occupato.
4. Sul thread di encoding, `JpegEncoder.encode` passa da I420 a NV21 e da NV21 a JPEG.
5. `MjpegServer.publish` aggiorna `latest` e fa `notifyAll()`.
6. Ogni client su `/stream` riceve il JPEG come parte del multipart.
7. Il browser lo mostra, e intanto `record.py` lo salva su disco con i timestamp.

Il flusso di controllo è questo: i permessi Android portano a `Wearables.initialize`, poi alla registrazione con Meta AI (una volta sola), al permesso fotocamera, alla sessione, alla camera e infine allo stream.

## Scelte di progetto da notare

- **Il laptop non richiede installazioni**: MJPEG funziona in qualunque browser, in OpenCV e in ffmpeg.
- **Nessuna libreria di terze parti** oltre a Meta e AndroidX. Server HTTP e parser MJPEG sono scritti a mano.
- **Si preferisce la latenza alla completezza**: i frame vengono scartati sia in encoding sia verso i client lenti.
- **Lo stream continua fuori dall'app** grazie a `RelayService`. Alcuni produttori (Xiaomi, Huawei, Samsung…) uccidono comunque le app in background: in quel caso serve impostare l'uso batteria su *Senza restrizioni*.
- **Mancano** test, audio e IMU. Nell'SDK audio e IMU sono ancora sperimentali, come dice il README.
