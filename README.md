# hyperish/opale

하이퍼리쉬(Hyperish) 프레임워크 패밀리의 **GPU 연산 기반 렌더링 엔진** 레포입니다. C4D급 렌더링과 실시간 동시성을 함께 챙기는 라이브러리를 목표로 하며, 어댑터는 Vulkan, D3D, Metal, WebGPU 네 가지를 지원 목표로 합니다.

아직 렌더러는 없습니다. 현재 크레이트는 네 어댑터 중 하나를 WebGPU 기본 한도로 열고, 경로 추적 커널과 같은 종류의 연산 커널이 그 어댑터에서 맞게 도는지 확인합니다.

```rust
let engine = opale::Engine::new(opale::AdapterRequest::default()).await?;
println!("{} on {}", engine.adapter().adapter, engine.adapter().name);

// 트리 순회, 저장 버퍼, atomic 큐를 쓰는 커널을 돌려 CPU 결과와 비교합니다.
let probe = engine.probe(1 << 16).await?;
println!("{} node visits in {} ms", probe.visits, probe.run_ms);
```

상위 범용 명세와 문서 상태 규칙(`확정` / `제안` / `미정`)은 [`hyperish/docs`](https://github.com/hyperish/docs)를 따릅니다.

| 문서 | 내용 |
|---|---|
| [제품 범위](docs/00-overview.md) | C4D급 렌더링과 실시간 동시성의 기준, 다른 주체와의 경계 |
| [사용 API](docs/01-dx-and-dsl.md) | 엔진·장면 편집·실시간 뷰·최종 렌더의 호출 순서 |
| [아키텍처](docs/02-architecture.md) | 계층, WebGPU 기준 경로, wavefront 경로 추적, 동시성 |
| [어댑터](docs/03-adapters-and-pipeline.md) | 네 어댑터의 계약과 구현 방식, 호스트 연결 |
| [결정 기록](docs/04-open-questions.md) | 열린 결정과 범위 변경 이력 |
| [구현 계획](docs/05-implementation-plan.md) | 구현 상태, 단계별 완료 기준 |

## 라이선스

Licensed under the [MIT License](LICENSE).
