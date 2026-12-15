# Light

Light is off by default. When enabled it applies the map editor's reviewed placements from `lights.json` beside the plugin. Unreviewed lights retain their game settings.

- A lamp can move to its fixture, combine several lights of the same kind or share light between fixtures. The game still controls colour and activation throughout the day.
- A moved light keeps its original clipping volume. A merged light can borrow a larger nearby volume. Only a point light can turn to match a differently oriented volume. Shadowed spots stay spots.
- Room fills without a visible source still illuminate surfaces. Fog ignores them.
- The Mode setting picks how much changes: Vanilla leaves every light as the game has it, Fog only keeps room fills out of fog and changes nothing else, Real light applies the whole fix list.
- Disabling Light removes split copies and restores the original lights, including the latest activation requested by the game.

## Verification

Run `dotnet build FFXIVLumina -c Release` followed by `dotnet run --project tools/light-check -c Release -- FFXIVLumina/bin/Release/lights.json MapEditor/LightReview/lights.json` from the repository root. This checks the packaged file with the runtime reader and exercises repeated edits in the editor.

In Limsa Lominsa Lower Decks, check level `s1t2` and lantern `0040271F.04000000` at night. It should keep its own light, and the room fill `00402B99.00000000` beside it should still light the room. Compare fog, a day/night transition, a zone change and disabling Light with the same view. Check for off-thread callbacks or errors. Moving or animated groups may reposition their lights again.
