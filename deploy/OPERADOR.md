# Quiosque Motion Lab — operação

## Ligar e desligar

- Para ligar agora: `launchctl kickstart -k gui/$(id -u)/com.motionlab.experience`.
- Para desligar temporariamente: `launchctl bootout gui/$(id -u)/com.motionlab.experience`.
- Para voltar a ligar depois: use o comando `kickstart` acima. O quiosque inicia ao entrar na sessão do macOS.
- Para remover a instalação: execute `deploy/macos/uninstall.sh` no Terminal, dentro do projeto.

## Verificar e consultar logs

- Estado: `launchctl print gui/$(id -u)/com.motionlab.experience`.
- Watchdog: `~/Library/Logs/MotionLab/kiosk.log`.
- Saída de inicialização: `~/Library/Logs/MotionLab/launchd.out.log` e `launchd.err.log`.
- A página local usa `http://127.0.0.1:8000/`.

## Se a câmera não aparecer

1. Em **Ajustes do Sistema → Privacidade e Segurança → Câmera**, permita o acesso ao Terminal ou ao aplicativo usado para iniciar o quiosque; feche e abra a sessão do quiosque depois.
2. Se usar a câmera do iPhone (Câmera de Continuidade), confirme que o iPhone está disponível e selecionado pelo macOS. Se a imagem ficar preta ou não aparecer, desconecte e reconecte o iPhone, ou use uma webcam USB.
3. Confira `launchd.err.log` e reinicie o serviço com `kickstart`.

## Sair da tela cheia

Pressione `Esc` ou `Control+Command+F`. Se o navegador não responder, use `Command+Tab` para mudar de aplicativo.

## Privacidade

A experiência processa a imagem localmente. Imagens, rostos e dados de pose não são gravados; os logs do watchdog registram apenas eventos operacionais, como reinícios e falhas de saúde.
